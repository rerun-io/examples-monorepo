// robocap-live-ctl is the run control the RoboCapLive app talks to (:8091), beside the stock robocap-panel (:8090).
// A start runs robocap-live through the panel's run supervisor (`robocap-panel handoff`, which pauses the vendor
// recorder and gives the cameras back afterwards); the run saves its Rerun stream to an .rrd and serves the same
// stream on a cap-local gRPC server (:9877) that the app's Rerun viewer reads.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type ctlServer struct {
	root          string
	testDir       string
	runDir        string
	stockPanel    string
	saveDir       string
	grpcPort      int
	saveMinFreeGB float64
	maxA76Khz     int
	maxA55Khz     int
	maxNpuHz      int
	threadsA55    string

	panelClient *http.Client

	mu         sync.Mutex
	phase      string // "idle", "starting", "streaming", "stopping"
	origNpuMax string
	handoffPID int
	logPath    string
	savePath   string
	lastExit   string
}

func main() {
	log.SetFlags(log.Ltime)
	port := flag.Int("port", 8091, "HTTP listen port")
	bind := flag.String("bind", "0.0.0.0", "HTTP bind address")
	root := flag.String("root", "/root/robocap-live", "RoboCap live root directory (bin/robocap-panel, rig.json, models/)")
	testDir := flag.String("test-dir", "/root/robocap-live/test", "Directory holding the robocap-live binary and the display asset")
	runDir := flag.String("run-dir", "/tmp/robocap-live-ctl", "Directory for run logs and summaries")
	stockPanel := flag.String("stock-panel", "http://127.0.0.1:8090", "Stock robocap-panel URL whose /api/status (thermal, power, Wi-Fi) is passed through")
	saveDir := flag.String("save-dir", "/frodobots_disk/robocap-live-test", "Directory for the runs' .rrd recordings (empty: do not save)")
	grpcPort := flag.Int("grpc-server-port", 9877, "Cap-local Rerun gRPC server port the app's viewer reads")
	saveMinFreeGB := flag.Float64("save-min-free-gib", 4.0, "Stop saving when free disk space drops below this many GiB")
	maxA76Khz := flag.Int("max-a76-khz", 1008000, "A76 cpufreq cap during runs, for thermal headroom (0: no cap)")
	maxA55Khz := flag.Int("max-a55-khz", 1008000, "A55 cpufreq cap during runs, for thermal headroom (0: no cap)")
	maxNpuHz := flag.Int("max-npu-hz", 500000000, "NPU devfreq max_freq during runs, restored after (0: no cap)")
	threadsA55 := flag.String("threads-a55", "0-5", "CPU mask for capture, encoders and I/O")
	flag.Parse()

	if err := os.MkdirAll(*runDir, 0o755); err != nil {
		log.Fatalf("mkdir %s: %v", *runDir, err)
	}
	s := &ctlServer{
		root:          *root,
		testDir:       *testDir,
		runDir:        *runDir,
		stockPanel:    strings.TrimRight(*stockPanel, "/"),
		saveDir:       strings.TrimSpace(*saveDir),
		grpcPort:      *grpcPort,
		saveMinFreeGB: *saveMinFreeGB,
		maxA76Khz:     *maxA76Khz,
		maxA55Khz:     *maxA55Khz,
		maxNpuHz:      *maxNpuHz,
		threadsA55:    strings.TrimSpace(*threadsA55),
		panelClient:   &http.Client{Timeout: 3 * time.Second},
		phase:         "idle",
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/api/status", s.handleStatus)
	mux.HandleFunc("/api/start", s.handleStart)
	mux.HandleFunc("/api/stop", s.handleStop)
	srv := &http.Server{Addr: fmt.Sprintf("%s:%d", *bind, *port), Handler: mux}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		log.Printf("shutting down robocap-live-ctl...")
		s.stopAll()
		_ = srv.Close()
	}()

	log.Printf("robocap-live-ctl listening on http://%s:%d/ (test=%s)", *bind, *port, *testDir)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		log.Fatalf("listen: %v", err)
	}
}

const npuMaxFreqPath = "/sys/class/devfreq/fdab0000.npu/max_freq"

func (s *ctlServer) applyNpuCap() {
	if s.maxNpuHz <= 0 {
		return
	}
	origBytes, err := os.ReadFile(npuMaxFreqPath)
	if err != nil {
		return
	}
	orig := strings.TrimSpace(string(origBytes))
	if orig == "" {
		return
	}
	if err := os.WriteFile(npuMaxFreqPath, []byte(strconv.Itoa(s.maxNpuHz)+"\n"), 0o644); err != nil {
		log.Printf("WARNING: could not set NPU max_freq=%d: %v", s.maxNpuHz, err)
		return
	}
	s.mu.Lock()
	if s.origNpuMax == "" {
		s.origNpuMax = orig
	}
	s.mu.Unlock()
	log.Printf("temporarily capped NPU max_freq=%d (was %s)", s.maxNpuHz, orig)
}

func (s *ctlServer) restoreNpuCap() {
	s.mu.Lock()
	orig := s.origNpuMax
	s.origNpuMax = ""
	s.mu.Unlock()
	if orig == "" {
		return
	}
	if err := os.WriteFile(npuMaxFreqPath, []byte(orig+"\n"), 0o644); err != nil {
		log.Printf("WARNING: could not restore NPU max_freq=%s: %v", orig, err)
	} else {
		log.Printf("restored NPU max_freq=%s", orig)
	}
}

func (s *ctlServer) stopAll() {
	s.restoreNpuCap()
	s.mu.Lock()
	hpid := s.handoffPID
	s.mu.Unlock()
	if hpid > 0 {
		_ = syscall.Kill(hpid, syscall.SIGTERM)
		time.Sleep(2 * time.Second)
	}
}

// handleStatus answers the stock panel's status (thermal, power, Wi-Fi) with this ctl's run added under "run".
func (s *ctlServer) handleStatus(w http.ResponseWriter, r *http.Request) {
	out := map[string]any{}
	if resp, err := s.panelClient.Get(s.stockPanel + "/api/status"); err == nil {
		defer resp.Body.Close()
		_ = json.NewDecoder(resp.Body).Decode(&out)
	}

	s.mu.Lock()
	logPath := s.logPath
	s.mu.Unlock()
	statusLine := ""
	if logPath != "" {
		statusLine = latestStatusLine(logPath)
	}
	s.mu.Lock()
	// robocap-live prints its first per-second line once frames flow.
	if s.phase == "starting" && statusLine != "" {
		s.phase = "streaming"
	}
	out["run"] = map[string]any{
		"running":     s.phase != "idle",
		"phase":       s.phase,
		"status":      statusLine,
		"last_exit":   s.lastExit,
		"handoff_pid": s.handoffPID,
		"save_rrd":    s.savePath,
	}
	s.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(out)
}

func (s *ctlServer) handleStart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeResult(w, false, nil, "method not allowed")
		return
	}
	_ = r.ParseForm()
	opts := runOptions{
		root:        s.root,
		testDir:     s.testDir,
		videoCams:   formOr(r, "video_cameras", "0,1,2,3,4,5"),
		videoBps:    formInt(r, "video_bps", 2_500_000, 500_000, 8_000_000),
		slamHz:      formInt(r, "slam_hz", 15, 1, 30),
		slamLane:    formOr(r, "slam_lane", "gpu"),
		hands:       formBool(r, "hands", true),
		durationS:   formInt(r, "duration_s", 0, 0, 7200),
		grpcPort:    s.grpcPort,
		saveMinFree: s.saveMinFreeGB,
		maxA76Khz:   s.maxA76Khz,
		maxA55Khz:   s.maxA55Khz,
		threadsA55:  s.threadsA55,
	}
	if opts.slamLane != "cpu" {
		opts.slamLane = "gpu"
	}

	s.mu.Lock()
	if s.phase != "idle" {
		cur := s.phase
		s.mu.Unlock()
		writeResult(w, false, nil, fmt.Sprintf("a run is already %s (wait for idle)", cur))
		return
	}
	s.phase = "starting"
	s.mu.Unlock()
	fail := func(msg string) {
		s.mu.Lock()
		s.phase = "idle"
		s.mu.Unlock()
		writeResult(w, false, nil, msg)
	}

	stamp := time.Now().Unix()
	logPath := filepath.Join(s.runDir, fmt.Sprintf("live-%d.log", stamp))
	opts.summaryPath = filepath.Join(s.runDir, fmt.Sprintf("summary-%d.json", stamp))
	logFile, err := os.Create(logPath)
	if err != nil {
		fail(fmt.Sprintf("create log: %v", err))
		return
	}
	if s.saveDir != "" {
		_ = os.MkdirAll(s.saveDir, 0o755)
		opts.savePath = filepath.Join(s.saveDir, fmt.Sprintf("robocap-live-%d.rrd", stamp))
	}
	// DataForge's RoboCap display asset (dataforge.apis.robocap_live_display): the static scene and the default layout.
	if display := filepath.Join(s.testDir, "robocap-live-display-dataforge.rrd"); fileExists(display) {
		opts.display = display
	}

	s.applyNpuCap()
	cmd := exec.Command(filepath.Join(s.root, "bin/robocap-panel"), runArgs(opts)...)
	cmd.Dir = s.root
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		s.restoreNpuCap()
		_ = logFile.Close()
		fail(fmt.Sprintf("spawn handoff: %v", err))
		return
	}

	pid := cmd.Process.Pid
	s.mu.Lock()
	s.handoffPID = pid
	s.logPath = logPath
	s.savePath = opts.savePath
	s.mu.Unlock()
	log.Printf("started handoff pid=%d bps=%d hands=%v slam=%dHz save=%s", pid, opts.videoBps, opts.hands, opts.slamHz, opts.savePath)

	go func() {
		err := cmd.Wait()
		_ = logFile.Close()
		status := "ok"
		if err != nil {
			status = err.Error()
		}
		log.Printf("handoff pid=%d exited (%s)", pid, status)
		s.mu.Lock()
		if s.handoffPID == pid {
			s.handoffPID = 0
			s.phase = "idle"
			s.lastExit = status
		}
		s.mu.Unlock()
		s.restoreNpuCap()
	}()

	writeResult(w, true, map[string]any{"pid": pid, "log_path": logPath, "save_path": opts.savePath, "warnings": []string{}}, "")
}

func (s *ctlServer) handleStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeResult(w, false, nil, "method not allowed")
		return
	}
	s.mu.Lock()
	pid := s.handoffPID
	if pid == 0 {
		s.mu.Unlock()
		writeResult(w, false, nil, "no active run")
		return
	}
	s.phase = "stopping"
	s.mu.Unlock()

	log.Printf("stopping handoff pid=%d via SIGTERM", pid)
	if err := syscall.Kill(pid, syscall.SIGTERM); err != nil {
		writeResult(w, false, nil, fmt.Sprintf("signal pid %d: %v", pid, err))
		return
	}
	writeResult(w, true, map[string]any{"stopping_pid": pid}, "")
}

func writeResult(w http.ResponseWriter, ok bool, result any, errMsg string) {
	w.Header().Set("Content-Type", "application/json")
	if ok {
		_ = json.NewEncoder(w).Encode(map[string]any{"ok": true, "result": result})
	} else {
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(map[string]any{"ok": false, "error": errMsg})
	}
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

func formOr(r *http.Request, key, fallback string) string {
	if v := strings.TrimSpace(r.FormValue(key)); v != "" {
		return v
	}
	return fallback
}

func formInt(r *http.Request, key string, fallback, lo, hi int) int {
	v, err := strconv.Atoi(strings.TrimSpace(r.FormValue(key)))
	if err != nil {
		return fallback
	}
	return min(max(v, lo), hi)
}

func formBool(r *http.Request, key string, fallback bool) bool {
	v := strings.TrimSpace(r.FormValue(key))
	if v == "" {
		return fallback
	}
	return v == "on" || v == "1" || v == "true"
}

// latestStatusLine is robocap-live's last per-second line ("[  12 s] ..."), from the log's last 64 KiB: the app polls every
// 1.5 s and a run's log grows for hours.
func latestStatusLine(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	if info, err := f.Stat(); err == nil && info.Size() > 64<<10 {
		_, _ = f.Seek(-64<<10, io.SeekEnd)
	}
	latest := ""
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "[") && strings.Contains(line, " s]") {
			latest = line
		}
	}
	return latest
}

// runOptions is one run's robocap-live command line, as handleStart resolved it.
type runOptions struct {
	root, testDir                         string
	videoBps, slamHz, grpcPort, durationS int
	videoCams, slamLane, summaryPath      string
	savePath, display, threadsA55         string
	hands                                 bool
	saveMinFree                           float64
	maxA76Khz, maxA55Khz                  int
}

// supervisorMarginS lets robocap-live's own duration stop drain capture and flush the file before the supervisor's limit.
const supervisorMarginS = 45

// runArgs is the robocap-panel handoff command line of a run: the supervisor's time limit, then robocap-live, which
// streams the 1080p colour video, SLAM, hands, IMU and magnetometer to the .rrd and its gRPC server.
func runArgs(o runOptions) []string {
	maxSuperS := 0
	if o.durationS > 0 {
		maxSuperS = o.durationS + supervisorMarginS
	}
	handsArg := "off"
	if o.hands {
		handsArg = "on"
	}
	args := []string{
		"handoff",
		strconv.Itoa(maxSuperS),
		filepath.Join(o.testDir, "robocap-live"),
		"--source", "live",
		"--rig", filepath.Join(o.root, "rig.json"),
		"--nets", "rknn", filepath.Join(o.root, "models"),
		"--hands", handsArg,
		"--slam", "on",
		"--slam-hz", strconv.Itoa(o.slamHz),
		"--slam-lane", o.slamLane,
		"--video", "off",
		"--video-cameras", o.videoCams,
		"--colour-video-bps", strconv.Itoa(o.videoBps),
		"--grpc-server-port", strconv.Itoa(o.grpcPort),
		"--summary-json", o.summaryPath,
	}
	if o.savePath != "" {
		args = append(args, "--save", o.savePath, "--save-min-free-gib", fmt.Sprintf("%.2f", o.saveMinFree))
	}
	if o.maxA76Khz > 0 {
		args = append(args, "--max-a76-khz", strconv.Itoa(o.maxA76Khz))
	}
	if o.maxA55Khz > 0 {
		args = append(args, "--max-a55-khz", strconv.Itoa(o.maxA55Khz))
	}
	if o.threadsA55 != "" {
		args = append(args, "--threads-a55", o.threadsA55)
	}
	if o.display != "" {
		args = append(args, "--display", o.display)
	}
	if o.durationS > 0 {
		args = append(args, "--duration", strconv.Itoa(o.durationS))
	}
	return args
}

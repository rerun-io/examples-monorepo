package main

import (
	"slices"
	"testing"
)

func flagValue(args []string, flag string) (string, bool) {
	i := slices.Index(args, flag)
	if i < 0 || i+1 >= len(args) {
		return "", false
	}
	return args[i+1], true
}

func TestARunSavesAndServesTheColourStream(t *testing.T) {
	args := runArgs(runOptions{
		root: "/root/robocap-live", testDir: "/root/robocap-live/test", videoCams: "0,1,2,3,4,5", videoBps: 2_500_000,
		slamHz: 15, slamLane: "gpu", hands: true, grpcPort: 9877, summaryPath: "/tmp/s.json",
		savePath: "/frodobots_disk/x.rrd", saveMinFree: 4, display: "/root/robocap-live/test/robocap-live-display-dataforge.rrd",
	})
	want := map[string]string{
		"--grpc-server-port": "9877",
		"--colour-video-bps": "2500000",
		"--save":             "/frodobots_disk/x.rrd",
		"--display":          "/root/robocap-live/test/robocap-live-display-dataforge.rrd",
		"--video":            "off",
	}
	for flag, value := range want {
		if got, _ := flagValue(args, flag); got != value {
			t.Errorf("%s = %q, want %q: %v", flag, got, value, args)
		}
	}
	if args[0] != "handoff" || args[1] != "0" || args[2] != "/root/robocap-live/test/robocap-live" {
		t.Errorf("supervisor prefix: %v", args[:3])
	}
	if _, ok := flagValue(args, "--duration"); ok {
		t.Errorf("a run without a duration passes --duration: %v", args)
	}
}

func TestATimedRunGivesTheSupervisorAMargin(t *testing.T) {
	args := runArgs(runOptions{root: "/r", testDir: "/r/test", videoCams: "0", videoBps: 2_500_000, slamHz: 15, slamLane: "gpu", grpcPort: 9877, durationS: 60})
	if args[1] != "105" {
		t.Errorf("supervisor limit %q, want 60 + %d", args[1], supervisorMarginS)
	}
	if got, _ := flagValue(args, "--duration"); got != "60" {
		t.Errorf("--duration %q: %v", got, args)
	}
	if _, ok := flagValue(args, "--save"); ok {
		t.Errorf("no save dir must not save: %v", args)
	}
}

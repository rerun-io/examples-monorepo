# Run through the pixi tasks (k1-stereo-runtime-*, see pixi.toml): they provide the compilers, libc++, make and jq.
# The Qualcomm QNN SDK is licensed and external: point QNN_SDK_ROOT at its root (include/, lib/x86_64-linux-clang/).
SDK ?= $(QNN_SDK_ROOT)
ifeq ($(strip $(SDK)),)
ifneq ($(MAKECMDGOALS),clean)
$(error Set QNN_SDK_ROOT to the Qualcomm QNN SDK root)
endif
endif
# The x86 QNN SDK libraries need libc++ and libc++abi; the k1-stereo pixi feature installs them.
HOST_LIBS ?= $(CONDA_PREFIX)/lib
QNN_LIBS = $(SDK)/lib/x86_64-linux-clang:$(HOST_LIBS)$(if $(LD_LIBRARY_PATH),:$(LD_LIBRARY_PATH))
PYTHON ?= python
RRD_STREAM = $(PYTHON) ../../tools/rrd_replay.py
# Shared K1 recordings on the NAS: the X5 capture the unit tests read, the walk .rrd the integration targets replay.
X5_CAPTURE ?= /mnt/nas/ssd-8tb/datasets/k1-slam-clips/live_k1_20pairs.bin
WALK_RRD ?= /mnt/nas/ssd-8tb/scratch/slam-rs-anneal-2x/k1-walk-repro/walk.rrd
CROSS ?= aarch64-conda-linux-gnu-g++
FLAGS = -std=c++17 -ffp-contract=off -O3 -Wall -Wextra -pthread -isystem $(SDK)/include -Wl,--build-id=sha1
ARM_FLAGS = -march=armv8.2-a+fp16+dotprod -fopenmp
# Restore GCC’s link command to omit the host prefix injected by conda specs.
k1_stereo_qnn: main.cpp Makefile $(wildcard *.hpp)
	$(CROSS) $(FLAGS) -ffunction-sections -fdata-sections $(ARM_FLAGS) -c $< -o runner.o
	$(CROSS) -dumpspecs | sed -n '/^\*link_command:/,/^$$/p' > runner.specs
	$(CROSS) $(FLAGS) -specs=runner.specs -Wl,--gc-sections -static-libstdc++ -static-libgcc -s runner.o -Wl,-Bstatic -lgomp -Wl,-Bdynamic -ldl -o $@
test_k1_stereo_qnn: test.cpp $(wildcard *.hpp)
	$(CXX) -fopenmp $(FLAGS) $< -o $@
test: test_k1_stereo_qnn test-chain
	OMP_NUM_THREADS=2 ./test_k1_stereo_qnn $(X5_CAPTURE)
runner-host: main.cpp $(wildcard *.hpp)
	$(CXX) -fopenmp $(FLAGS) $< -o $@ -ldl
test_graph.so test_prompt.so: %.so: %.cpp model.hpp
	$(CXX) $(FLAGS) -shared -fPIC $< -o $@
test_coarse.so: test_graph.cpp model.hpp
	$(CXX) $(FLAGS) -DCOARSE -shared -fPIC $< -o $@
test_engine: test_engine.cpp $(wildcard *.hpp) test_graph.so
	$(CXX) -fopenmp $(FLAGS) $< -o $@ -ldl
integration: test_engine test-pipeline test-live
	$(RRD_STREAM) --rrd $(WALK_RRD) --max-pairs 11 | \
	  LD_LIBRARY_PATH=$(QNN_LIBS) OMP_NUM_THREADS=2 ./test_engine
# Live loopback: fake X5 + tee client + K1DEP001 receiver around the host runner.
.PHONY: test-live
test-live: runner-host test_graph.so test_live.py
	LD_LIBRARY_PATH=$(QNN_LIBS) OMP_NUM_THREADS=2 $(PYTHON) -I test_live.py ./runner-host ./test_graph.so

.PHONY: clean
clean:
	$(RM) runner.o runner.specs k1_stereo_qnn runner-host test_k1_stereo_qnn test-arm test_engine test_chain test_graph.so test_prompt.so test_coarse.so

.PHONY: test integration verify
verify: k1_stereo_qnn
	file $< | grep 'ARM aarch64'
	readelf -n $< | grep 'Build ID:'
	readelf -d $< | grep NEEDED
	! readelf -d $< | grep -E 'RPATH|RUNPATH'
	readelf -V $< | grep 'Name: GLIBC_'
	@test "$$(readelf -V $< | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1 | cut -d_ -f2 | awk -F. '{print ($$1==2 && $$2<=34)}')" = 1

.PHONY: test-pipeline
test-pipeline: runner-host test_graph.so test_depth_check.py
	@set -eu; dir=$$(mktemp -d); trap 'rm -r "$$dir"' EXIT; \
	export LD_LIBRARY_PATH=$(QNN_LIBS); \
	set -- replay --x5 - \
	  --backend cpu --model-lib ./test_graph.so --max-frames 13 --warmup 3; \
	$(RRD_STREAM) --rrd $(WALK_RRD) --max-pairs 13 | \
	  ./runner-host "$$@" --depth-out "$$dir/serial.k1dep" > "$$dir/serial.json"; \
	$(RRD_STREAM) --rrd $(WALK_RRD) --max-pairs 13 | \
	  ./runner-host "$$@" --pipeline --depth-out "$$dir/pipeline.k1dep" > "$$dir/pipeline.json"; \
	grep -q '"pipeline":true' "$$dir/pipeline.json"; \
	grep -q '"pipeline":false' "$$dir/serial.json"; \
	$(PYTHON) test_depth_check.py "$$dir/serial.k1dep" "$$dir/pipeline.k1dep" 13

test-arm: test.cpp Makefile $(wildcard *.hpp)
	$(CROSS) $(FLAGS) $(ARM_FLAGS) -static -s $< -o $@

test_chain: test_chain.cpp
	$(CXX) $(FLAGS) $< -o $@

.PHONY: test-chain
test-chain: runner-host test_coarse.so test_prompt.so test_chain test_chain_fixture.py
	@set -eu; dir=$$(mktemp -d); trap 'rm -r "$$dir"' EXIT; \
	export LD_LIBRARY_PATH=$(QNN_LIBS); \
	$(PYTHON) test_chain_fixture.py "$$dir"; \
	set -- replay --x5 - --backend cpu --warmup 2; \
	$(RRD_STREAM) --rrd "$$dir/scene.rrd" | ./runner-host "$$@" --model-lib ./test_coarse.so --output-mode depth --pipeline \
	  --profile-json "$$dir/profile" --refine-model-lib ./test_prompt.so --refine-input-norm unit01 --depth-out "$$dir/chain.k1dep" > "$$dir/stats"; \
	jq -e '.frame == 0 and (.ops | length > 0 and length <= 30) and ([.ops[].stage] | unique == [1,2]) and all(.ops[]; (.identifier | type == "string") and .type == 404 and .unit == 1 and (.value_us | type == "number"))' "$$dir/profile"; \
	jq -e '.frames == 6 and .stage1_p50_ms > 0 and .bridge_p50_ms > 0 and .stage2_p50_ms > 0 and .total_p50_ms > .stage2_p50_ms and .fps > 0' "$$dir/stats"; \
	./test_chain "$$dir/chain.k1dep" chain; \
	$(RRD_STREAM) --rrd "$$dir/scene.rrd" | ./runner-host "$$@" --model-lib ./test_prompt.so --input-norm unit01 --prompt-file "$$dir/prompt.f32" \
	  --pipeline --target-fps 60 --depth-out "$$dir/single.k1dep" > "$$dir/solo"; \
	jq -e '.frames == 6 and .fps <= 60.01' "$$dir/solo"; \
	./test_chain "$$dir/single.k1dep" standalone; \
	$(RRD_STREAM) --rrd "$$dir/scene.rrd" | ./runner-host "$$@" --model-lib ./test_prompt.so --input-norm unit01 --prompt-file "$$dir/prompt.f32" \
	  --output-mode logits_sigmoid --depth-out "$$dir/logits.k1dep" > "$$dir/standalone_logits"; \
	./test_chain "$$dir/logits.k1dep" single_logits; \
	$(RRD_STREAM) --rrd "$$dir/scene.rrd" | ./runner-host "$$@" --model-lib ./test_coarse.so --output-mode depth --pipeline \
	  --refine-model-lib ./test_prompt.so --refine-input-norm unit01 --refine-output-mode logits_sigmoid \
	  --depth-out "$$dir/refined.k1dep" > "$$dir/refined_logits"; \
	./test_chain "$$dir/refined.k1dep" chain_logits

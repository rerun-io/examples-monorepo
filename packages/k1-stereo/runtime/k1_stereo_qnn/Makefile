SDK ?= $(HOME)/work/k1-stereo/qirp-sdk
CROSS ?= $(HOME)/.paseo/worktrees/26sr02x6/k1-stereo-depth/.pixi/envs/robocap-cross/bin/aarch64-conda-linux-gnu-g++
FLAGS = -std=c++17 -ffp-contract=off -O3 -Wall -Wextra -pthread -isystem $(SDK)/include -Wl,--build-id=sha1
ARM_FLAGS = -march=armv8.2-a+fp16+dotprod -fopenmp
# Restore GCC’s link command to omit the host prefix injected by conda specs.
k1_stereo_qnn: main.cpp Makefile $(wildcard *.hpp)
	$(CROSS) $(FLAGS) -ffunction-sections -fdata-sections $(ARM_FLAGS) -c $< -o runner.o
	$(CROSS) -dumpspecs | sed -n '/^\*link_command:/,/^$$/p' > runner.specs
	$(CROSS) $(FLAGS) -specs=runner.specs -Wl,--gc-sections -static-libstdc++ -static-libgcc -s runner.o -Wl,-Bstatic -lgomp -Wl,-Bdynamic -ldl -o $@
test_k1_stereo_qnn: test.cpp $(wildcard *.hpp)
	$(CXX) -fopenmp $(FLAGS) $< -o $@
test: test_k1_stereo_qnn
	OMP_NUM_THREADS=2 ./test_k1_stereo_qnn
runner-host: main.cpp $(wildcard *.hpp)
	$(CXX) -fopenmp $(FLAGS) $< -o $@ -ldl
test_graph.so: test_graph.cpp model.hpp
	$(CXX) $(FLAGS) -shared -fPIC $< -o $@
test_engine: test_engine.cpp $(wildcard *.hpp) test_graph.so
	$(CXX) -fopenmp $(FLAGS) $< -o $@ -ldl
integration: test_engine test-pipeline
	LD_LIBRARY_PATH=$(SDK)/lib/x86_64-linux-clang:$(LD_LIBRARY_PATH) OMP_NUM_THREADS=2 ./test_engine

.PHONY: test integration verify
verify: k1_stereo_qnn
	file $< | grep 'ARM aarch64'
	readelf -n $< | grep 'Build ID:'
	readelf -d $< | grep NEEDED
	! readelf -d $< | grep -E 'RPATH|RUNPATH'
	readelf -V $< | grep 'Name: GLIBC_'
	@test "$$(readelf -V $< | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1 | cut -d_ -f2 | awk -F. '{print ($$1==2 && $$2<=34)}')" = 1

.PHONY: test-pipeline
test-pipeline: runner-host test_graph.so
	@set -eu; dir=$$(mktemp -d); \
	export LD_LIBRARY_PATH=$(SDK)/lib/x86_64-linux-clang:$${LD_LIBRARY_PATH:-}; \
	set -- replay --clip /mnt/nas/ssd-8tb/datasets/k1-slam-clips/daytime_k1.clip \
	  --backend cpu --model-lib ./test_graph.so --max-frames 13 --warmup 3 \
	  --dump-frames 0,1,2,3,4,5,6,7,8,9,10,11,12; \
	./runner-host "$$@" --dump-dir "$$dir/serial" > "$$dir/serial.json"; \
	./runner-host "$$@" --pipeline --dump-dir "$$dir/pipeline" > "$$dir/pipeline.json"; \
	grep -q '"pipeline":true' "$$dir/pipeline.json"; \
	grep -q '"pipeline":false' "$$dir/serial.json"; \
	test "$$(find "$$dir/serial" -name '*.f32' | wc -l)" = 13; \
	if cmp -s "$$dir/serial/depth_f0000.f32" "$$dir/serial/depth_f0012.f32"; then exit 1; fi; \
	diff -rq "$$dir/serial" "$$dir/pipeline"; \
	echo 'PASS serial/pipeline bit-identical 13 depth maps and header'; \
	rm -r "$$dir"

test-arm: test.cpp Makefile $(wildcard *.hpp)
	$(CROSS) $(FLAGS) $(ARM_FLAGS) -static -s $< -o $@

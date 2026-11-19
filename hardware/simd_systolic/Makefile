PYTHON ?= python3
STAGES ?= 2
ROWS ?= 2
JOBS ?= 8
SIMULATOR ?= $(shell PYTHONPATH=python $(PYTHON) -c 'from simd_eval.architecture import ARCH; print("vcs" if ARCH["process"] == "tsmc7" else "verilator")')
SIM_SUFFIX = $(if $(filter vcs,$(SIMULATOR)),_vcs,)
TSMC7_OUT ?= artifacts/tsmc7_migration/acceptance
BASELINE ?= artifacts/tsmc7_migration/baseline_qualified/acceptance.json
PERIOD_NS ?= $(shell PYTHONPATH=python $(PYTHON) -c 'from simd_eval.architecture import CORE_PS; print(CORE_PS/1000)')
ifneq ($(STAGES),2)
$(error Only STAGES=2 is supported)
endif
.PHONY: bootstrap alu pe array system gemm dma check smoke regression physical clean
bootstrap:
	$(PYTHON) scripts/bootstrap.py
alu:
	$(PYTHON) scripts/build.py --kind alu --stages $(STAGES) --simulator $(SIMULATOR) -j $(JOBS)
pe:
	$(PYTHON) scripts/build.py --kind pe --stages $(STAGES) --hierarchical --simulator $(SIMULATOR) -j $(JOBS)
	$(PYTHON) scripts/check_pe.py --stages $(STAGES) --build-dir .build/pe_$(STAGES)_1x1$(SIM_SUFFIX)
	$(PYTHON) scripts/check_pe_state.py --build-dir .build/pe_$(STAGES)_1x1$(SIM_SUFFIX)
	$(PYTHON) scripts/check_ii.py --stages $(STAGES) --build-dir .build/pe_$(STAGES)_1x1$(SIM_SUFFIX)
array:
	$(PYTHON) scripts/build.py --kind array --stages $(STAGES) --rows $(ROWS) --hierarchical --simulator $(SIMULATOR) -j $(JOBS)
system:
	$(PYTHON) scripts/build.py --kind system --stages $(STAGES) --rows $(ROWS) --hierarchical --simulator $(SIMULATOR) -j $(JOBS)
gemm:
	$(PYTHON) scripts/build.py --kind gemm --stages $(STAGES) --rows $(ROWS) --hierarchical --simulator $(SIMULATOR) -j $(JOBS)
dma:
	$(PYTHON) scripts/build.py --kind dma --simulator $(SIMULATOR) -j $(JOBS)
	$(PYTHON) scripts/build.py --kind write_dma --simulator $(SIMULATOR) -j $(JOBS)
	$(PYTHON) scripts/check_dma.py --simulator $(SIMULATOR)
check:
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py' -v
smoke: check alu array system gemm
	$(PYTHON) scripts/check_alu.py --stages $(STAGES) --stall --build-dir .build/alu_$(STAGES)_1x1$(SIM_SUFFIX)
	$(PYTHON) scripts/check_array.py --stages $(STAGES) --rows $(ROWS) --cols $(ROWS) --pipelined-read --build-dir .build/array_$(STAGES)_$(ROWS)x$(ROWS)$(SIM_SUFFIX)
	$(PYTHON) scripts/check_array_cycles.py --build-dir .build/array_$(STAGES)_$(ROWS)x$(ROWS)$(SIM_SUFFIX)
	$(PYTHON) scripts/check_array_events.py --build-dir .build/array_$(STAGES)_$(ROWS)x$(ROWS)$(SIM_SUFFIX)
	$(PYTHON) scripts/check_auxiliary.py --stages $(STAGES) --dram --build-dir .build/system_$(STAGES)_$(ROWS)x$(ROWS)$(SIM_SUFFIX)
	$(PYTHON) scripts/check_descriptor.py --stages $(STAGES) --rows $(ROWS) --cols $(ROWS) --dram --smoke --build-dir .build/gemm_$(STAGES)_$(ROWS)x$(ROWS)$(SIM_SUFFIX)
regression:
	$(PYTHON) scripts/regression.py --jobs $(JOBS)
physical: pnr-tsmc7
clean:
	rm -rf .build target project/target

.PHONY: migration-check
migration-check:
	$(PYTHON) scripts/verify_migration.py --jobs $(JOBS) --simulator $(SIMULATOR)

.PHONY: prepare-tsmc7 verify-tsmc7 synth-tsmc7 pnr-tsmc7 sta-tsmc7 gls-tsmc7 tsmc7
prepare-tsmc7:
	$(PYTHON) scripts/prepare_tsmc7.py
	$(PYTHON) physical/synopsys.py --stage libraries
verify-tsmc7:
	$(PYTHON) scripts/tsmc7_flow.py --stage verify --baseline $(BASELINE) --out $(TSMC7_OUT) --jobs $(JOBS)
synth-tsmc7:
	$(PYTHON) scripts/tsmc7_flow.py --stage synth --baseline $(BASELINE) --out $(TSMC7_OUT) --jobs $(JOBS)
pnr-tsmc7:
	$(PYTHON) scripts/tsmc7_flow.py --stage pnr --baseline $(BASELINE) --out $(TSMC7_OUT) --jobs $(JOBS)
sta-tsmc7:
	$(PYTHON) scripts/tsmc7_flow.py --stage sta --baseline $(BASELINE) --out $(TSMC7_OUT) --jobs $(JOBS)
gls-tsmc7:
	$(PYTHON) scripts/tsmc7_flow.py --stage gls --baseline $(BASELINE) --out $(TSMC7_OUT) --jobs $(JOBS)
tsmc7:
	$(PYTHON) scripts/tsmc7_flow.py --stage all --baseline $(BASELINE) --out $(TSMC7_OUT) --jobs $(JOBS)

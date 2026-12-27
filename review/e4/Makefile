PYTHON ?= /workspace/env/bin/python
CXX ?= g++
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

.PHONY: all verify certify robust secondary
all: runs.so
	$(PYTHON) -u reader.py
	$(PYTHON) -u adjacent.py
	$(PYTHON) -u report.py

verify: runs.so
	$(PYTHON) -u direct.py

runs.so: runs.cpp
	$(CXX) -O3 -std=c++17 -fPIC -shared -Wall -Wextra -o $@ $<

certificate.so: certificate.cpp
	$(CXX) -O3 -std=c++17 -fPIC -shared -Wall -Wextra -o $@ $<

certify: certificate.so
	$(PYTHON) -u certify.py

robust_native.so: robust.cpp
	$(CXX) -O3 -std=c++17 -fPIC -shared -Wall -Wextra -o $@ $<

robust: runs.so robust_native.so
	$(PYTHON) -u robust.py

secondary: runs.so certificate.so robust_native.so
	$(PYTHON) -u certify.py
	$(PYTHON) -u extra_c.py
	$(PYTHON) -u sensitivity.py
	$(PYTHON) -u robust.py
	$(PYTHON) -u dependence.py
	$(PYTHON) -u test_box.py
	$(PYTHON) -u box_bench.py
	$(PYTHON) -u witness.py

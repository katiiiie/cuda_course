NVCC = nvcc

TARGET = aid3d
SRC = aid3d.cu

CFLAGS = -Xcompiler=-fopenmp -arch=sm_35 -O3

all:
	$(NVCC) $(CFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)

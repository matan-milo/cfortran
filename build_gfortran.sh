rm -f *.exe

cd ./src
rm -f *.o *.mod

gfortran -c -fcray-pointer -O3 driver.f90
nvcc -c ext_lib.cu
gfortran -o  ../load_lib.exe *.o -lstdc++  -L/usr/local/cuda-7.0/lib64 -lcudart
#gfortran -o  ../load_lib.exe *.o

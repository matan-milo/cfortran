rm -f *.exe

cd ./src
rm -f *.o *.mod

gfortran -c -fcray-pointer -O3 driver.f90
/usr/local/cuda/bin/nvcc -c ext_lib.cu
gfortran -o  ../load_lib.exe *.o -lstdc++ -L/usr/local/cuda/lib64/ -lcudart -lnvToolsExt
#gfortran -o  ../load_lib.exe *.o

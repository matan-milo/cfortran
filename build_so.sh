rm -f *.exe

#cd ./src
rm -f *.o *.mod *.so

gfortran -c -fcray-pointer -O3 src/driver.f90
/usr/local/cuda/bin/nvcc --shared -o libext_lib.so src/ext_lib.cu --compiler-options '-fPIC' -L/usr/local/cuda/lib64/ -lnvToolsExt
#/usr/local/cuda-6.5/bin/nvcc -c ext_lib.cu
gfortran -o  load_lib.exe driver.o -lstdc++ -L/usr/local/cuda/lib64/ -lcudart -L. -lext_lib

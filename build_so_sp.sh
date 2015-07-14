rm -f *.exe

#cd ./src
rm -f *.o *.mod *.so

gfortran -c -fcray-pointer -freal-8-real-4 -O3 src/driver.f90
/usr/local/cuda-6.5/bin/nvcc -DSINGLE_PRECISION_INTERP --shared -o libext_lib.so src/ext_lib.cu --compiler-options '-fPIC' -L/usr/local/cuda-6.5/targets/x86_64-linux/lib/ -lnvToolsExt
#/usr/local/cuda-6.5/bin/nvcc -c ext_lib.cu
gfortran -o  load_lib.exe driver.o -lstdc++ -L/usr/local/cuda-6.5/targets/x86_64-linux/lib/ -lcudart -L. -lext_lib

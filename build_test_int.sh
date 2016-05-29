rm -f *.o *.mod *.exe

#cd ./src
rm -f *.o *.mod

#gfortran -fdefault-integer-8 -ffree-line-length-none -m64 -mcmodel=medium -c -fcray-pointer -O3 ./src/mod_constantes.f95
#gfortran -fdefault-integer-8 -ffree-line-length-none -m64 -mcmodel=medium -c -fcray-pointer -O3 ./src/mod_vec3.f95
gfortran -fdefault-integer-8 -ffree-line-length-none -m64 -mcmodel=medium -I./unit_test_utils -c -fcray-pointer -O3 src/test_int.f90
/usr/local/cuda-6.5/bin/nvcc --shared -o libext_lib.so src/ext_lib.cu --compiler-options '-fPIC' -L/usr/local/cuda-6.5/targets/x86_64-linux/lib/ -lnvToolsExt
gfortran -fdefault-integer-8 -m64 -mcmodel=medium -o test_int.exe test_int.o -lstdc++ -L/usr/local/cuda-6.5/targets/x86_64-linux/lib/ -lcudart -L. -L ./unit_test_utils -lUnitTestWrappers -lext_lib



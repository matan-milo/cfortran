rm -f *.exe
rm -f *.o *.mod

pgfortran -c -O3 -acc -Mcuda=cuda6.0 -Minfo=accel src/driver_all.f90
/usr/local/cuda-6.5/bin/nvcc --shared -o libext_lib.so src/ext_lib_cuda65.cu --compiler-options '-fPIC'
pgfortran  -o  load_lib_all.exe driver_all.o -pgc++libs -Mcuda=cuda6.0 -acc -L. -lext_lib


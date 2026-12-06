rm -f *.o *.mod *.exe

#cd ./src
rm -f *.o *.mod

#g++ -m64 -O0 -mcmodel=medium -I./unit_test_utils -c src/bw_test.cpp
/usr/local/cuda/bin/nvcc -G -o bw_test src/ext_lib.cu src/bw_test.cu -L/home/matan/projects/cfortran/unit_test_utils/ -lUnitTestWrappers  -L/usr/local/cuda/targets/x86_64-linux/lib/ -lnvToolsExt -Xptxas -O0 -use_fast_math
#gfortran -fdefault-integer-8 -m64 -mcmodel=medium -o bw_test.exe bw_test.o -lstdc++ -L/usr/local/cuda/targets/x86_64-linux/lib/ -lcudart -L. -L ./unit_test_utils -lUnitTestWrappers -lext_lib



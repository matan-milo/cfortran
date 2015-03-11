#include <stdio.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <math.h>
#include "/usr/local/cuda-6.5/targets/x86_64-linux/include/cuda_runtime_api.h"

template<class  T>
__global__ void vec_inc(T *vecIn, T *vecOut, int len)
{
    int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if( i < len ) {
        vecOut[i] = vecIn[i] + 1;
    }
}

template<class T>
__global__ void vec_sqr(T *vecIn, T *vecOut, int len)
{
    int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if( i < len ) {
        vecOut[i] = vecIn[i] * vecIn[i];
    }
}

template <class T>
class VectorOps
{
public:
    VectorOps() {};
    VectorOps(int len)
    {
	setLength(len);
    }
    
    void setLength(int len)
    {
	_len = len;
        std::cout << std::dec << " VectorOps::setLength():: length set to: " << _len << std::endl;
    }

    VectorOps& operator <<(T *);
    VectorOps& operator >>(T *);
    void inc();
    void sqr();

protected:
    int _len;
    std::vector<T> _data;
};

template<class T>
VectorOps<T>& VectorOps<T>::operator <<(T* input_seq)
{
    for(int i = 0; i < _len; i++) {
	_data.push_back(input_seq[i]);
    }
    
    std::cout << " input sequnce received" << std::endl;

    return *this;
}

template<class T>
VectorOps<T>& VectorOps<T>::operator >>(T* output_seq)
{
    for(int i = 0; i < _len; i++) {
	output_seq[i] = _data[i];
    }

    std::cout << " output sequnce transmitted" << std::endl;

    return *this;
}

template<class T>
void VectorOps<T>::inc()
{
    for(int i = 0; i < _len; i++) {
	_data[i]++;
    }

    std::cout << " stored sequence incremented" << std::endl;
}

template<class T>
void VectorOps<T>::sqr()
{
    //for(int i = 0; i < _len; i++) {
	//_data[i] = pow(_data[i], 2);
    //}
    int blocks, threads;
    double *d_in, *d_out;    


    cudaMalloc(&d_in, _len);
    cudeMalloc(&d_out, _len);
    
    cudaMemcpy(&(_data[0]), d_in, cudaMemcpyHostToDevice);

    threads = 64;
    blocks = (_len + threads - 1) / threads;

    vec_sqr<<<blocks, threads>>>(d_in, d_out, _len);

    cudaMemcpy(d_out, &(_data[0]), cudaMemcpyDeviceToHost);

    std::cout << " stored sequence squared" << std::endl;
}

template<class T>
void external_processing_imp(T *seq, int *n, T **pn)
{
    std::cout << " library function received " << std::hex <<  
	(long) seq << 
	" " << (long) (*pn) << 
	std::endl;

    VectorOps<T> vo(*n);
    
    vo << seq;
    vo.inc();
    vo.sqr();
    vo >> seq;
}
extern "C" 
{

void external_processing_i_(int *seq, int *n, int **pn)
{
    external_processing_imp(seq, n, pn);
}

void external_processing_f_(double *seq, int *n, double **pf)
{
    external_processing_imp(seq, n, pf);
}
}

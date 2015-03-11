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
	//printf("incrementing kernel: blockIdx = %d, threadIdx = %d, caculated element %d as %f (%f)\n", blockIdx.x, threadIdx.x, i, vecOut[i], vecIn[i]);
    }
}

template<class T>
__global__ void vec_sqr(T *vecIn, T *vecOut, int len)
{
    int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if( i < len ) {
        vecOut[i] = vecIn[i] * vecIn[i];
	//printf("squaring kernel: blockIdx = %d, threadIdx = %d, caculated element %d as %f (%f)\n", blockIdx.x, threadIdx.x, i, vecOut[i], vecIn[i]);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////

// GPU adaptation of first segment in interp_4_phase(). calculates the odd-phi elements of e_f

// the following kernel assumes:
// 1. temp[patch][phi][theta] - input as in serial code allocated on device, 
//    either the real or imaginary part. the kernel is launched once per part.
// 2. e_f[patch][phi*2][theta*2] - intermediate field corresponding in layout to temp. 
//    it will be reordered into final [phi][theta][patch] format in interp_4_phase_seg_3_kernel.
// 3. (MAX_EXTRA_POINTS >= extraPointsLen) and (MAX_FIELD_POINTS < [some resonable boundary]).
//    CPU code should ASSERT() on the former at least.
// 4. (extraPoints[0] < 0) and there exists a zeroIndex such as (extraPoints[zeroIndex] == 0).

#define MAX_EXTRA_POINTS 5

__device__ double3& operator +=(double3 &lhs, double3 rhs)
{
    lhs.x += rhs.x;
    lhs.y += rhs.y;
    lhs.z += rhs.z;

    return lhs;
}

__device__ double3 operator *(double3 &lhs, double rhs)
{
    double3 result;    

    result.x = lhs.x * rhs;
    result.y = lhs.y * rhs;
    result.z = lhs.z * rhs;

    return result;
}

__device__ double3& operator <<(double3 &lhs, double rhs)
{
    lhs.x = rhs;
    lhs.y = rhs;
    lhs.z = rhs;

    return lhs;
}

__global__ void interp_4_phase_seg_1_kernel(double3 *temp, double3* e_f,
				      int totalPatches, int plPCurr, int plTCurr, 
			 	      int plPNext, int plTNext, int *extraPoints, 
				      int extraPointsLen, int zeroIndex, double *CC)
{
    int i((blockIdx.x * blockDim.x) + threadIdx.x);

    int phiStride(totalPatches);
    int thetaStride(totalPatches * plPCurr); 
	
    int patchIndex(i % totalPatches);
    int phiIndex((i / phiStride) % plPCurr);
    int thetaIndex(i / thetaStride);

    double3 inputField[MAX_EXTRA_POINTS];
    double3 outputField;

    // TBD: accommodate for non-zero lower-bounds as well:
    if( thetaIndex > plTCurr ) {
        return;
    }

    if( phiIndex > plPCurr ) {
        return;
    }

    // read what you'll need:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = temp[((thetaIndex + extraPoints[extraIndex]) * thetaStride) + (phiIndex * phiStride) + patchIndex];
    }
    int P1 = -extraPoints[0];
    // in (-1) based indexation, Odd phy indices covered here are: -1,1,3,...,((PLp(L)- 1) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 1) * 2)
    int outputPhiIndex = ((phiIndex /*- P1*/) * 2) /*- 1*/;
    int outputPhiStride = phiStride;
    int outputThetaStride = (plPNext);
    // in (1) based indexation, Odd theta indices covered here are: 1,3,5,...,((PLt(L)- 2) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 2) * 2) - 2
    int outputThetaIndex = ((thetaIndex - P1) * 2) /*- 1*/;

    ////////////////// calculate and write odd-theta output field:
    e_f[(outputThetaIndex * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = inputField[zeroIndex];
    
    // point at even-theta output field point: 
    ++outputThetaIndex;
    // initialize:
    outputField << 0.0;
    // calculate output field point:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC[extraIndex];
    }
    // write it:
    e_f[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;

    __syncthreads();
    // here, all theta-odd_phi in output e_f[] have been written by all threads. time for theta-even_phi 
    // calculation, done from and to output e_f[]. bginning with first half of outpu-theta range:
    outputThetaIndex = thetaIndex;
    // in (1) based indexation, even theta indices covered here are: 2,4,6,...,(PLt(L)* 2) - 6 
    // => in zero based indexation, the above translates to: 1,3,5,...,(PLp(L) * 2) - 7
    outputPhiIndex = phiIndex * 2 + 1;
    // read what you'll need:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = temp[(outputThetaIndex * outputThetaStride) + 
	(((outputPhiIndex - 1) + (2 * extraPoints[extraIndex])) * outputPhiStride) + patchIndex];
    }
    // initialize:
    outputField << 0.0;
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC[extraIndex];
    }
    // write it:
    e_f[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;

    // now to the second half of output-theta range:
    outputThetaIndex = thetaIndex + plTCurr;
    // outputPhiIndex remains the same. read what you'll need:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = temp[(outputThetaIndex * outputThetaStride) + 
	(((outputPhiIndex - 1) + (2 * extraPoints[extraIndex])) * outputPhiStride) + patchIndex];
    }
    // initialize:
    outputField << 0.0;
    // calculate:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC[extraIndex];
    }
    // write it:
    e_f[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////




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

    T *_d_data;
};

template<class T>
VectorOps<T>& VectorOps<T>::operator <<(T* input_seq)
{
    for(int i = 0; i < _len; i++) {
    	_data.push_back(input_seq[i]);
    }
    
    cudaMalloc(&_d_data, _len * sizeof(T));
    cudaMemcpy(_d_data, input_seq, _len * sizeof(T), cudaMemcpyHostToDevice);

    std::cout << " input sequnce received" << std::endl;

    return *this;
}

template<class T>
VectorOps<T>& VectorOps<T>::operator >>(T* output_seq)
{
    //for(int i = 0; i < _len; i++) {
//	output_seq[i] = _data[i];
    //}

    cudaMemcpy(output_seq, _d_data,  _len * sizeof(T), cudaMemcpyDeviceToHost);
    cudaFree(_d_data);
    _d_data = 0;
    std::cout << " output sequnce transmitted" << std::endl;

    return *this;
}

template<class T>
void VectorOps<T>::inc()
{
    //for(int i = 0; i < _len; i++) {
	//_data[i]++;
    //}
    int blocks, threads;

    threads = 64;
    blocks = (_len + threads - 1) / threads;

    std::cout << "calling kernel with blocks = " << blocks << " threads = " << threads << " input legth = " << _len << std::endl;
    vec_inc<<<blocks, threads>>>(_d_data, _d_data, _len);
    std::cout << " stored sequence incremented" << std::endl;
}

template<class T>
void VectorOps<T>::sqr()
{
    //for(int i = 0; i < _len; i++) {
	//_data[i] = pow(_data[i], 2);
    //}
    
    int blocks, threads;

    threads = 64;
    blocks = (_len + threads - 1) / threads;

    std::cout << "calling kernel with blocks = " << blocks << " threads = " << threads << " input legth = " << _len << std::endl;
    
    vec_sqr<<<blocks, threads>>>(_d_data, _d_data, _len);

    std::cout << " stored sequence squared" << std::endl;
}

template<class T>
void external_processing_imp(T *seq, int *n)
{
    std::cout << " library function received " << std::hex <<  
	(long) seq << std::endl;

    VectorOps<T> vo(*n);
    
    vo << seq;
    vo.inc();
    vo.sqr();
    vo >> seq;
}
extern "C" 
{

void external_processing_i_(int *n, int **pn)
{
    external_processing_imp(*pn, n);
}

void external_processing_f_(int *n, double **pf)
{
    external_processing_imp(*pf, n);
}

}


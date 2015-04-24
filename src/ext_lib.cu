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
#define MAX_GRID_FLAT_LEN 20000000

struct ExtraPointsData 
{
    int at[MAX_EXTRA_POINTS];
};

struct CCData
{
    double at[MAX_EXTRA_POINTS];
};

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
			 	      int plPNext, int plTNext, ExtraPointsData extraPoints, 
				      int extraPointsLen, int zeroIndex, CCData CC)
{
    int i((blockIdx.x * blockDim.x) + threadIdx.x);

    int absoluteIndex;
    int phiStride(totalPatches);
    int thetaStride(totalPatches * plPCurr); 
	
    int patchIndex(i % totalPatches);
    int phiIndex((i / phiStride) % plPCurr);
    int thetaIndex(i / thetaStride);

    double3 inputField[MAX_EXTRA_POINTS];
    double3 outputField;
       
     // TBD: accommodate for non-zero lower-bounds as well:
    if( thetaIndex >= (plTCurr - 1) ) {
        //printf("!!!!!!!!!!!!!!!!!!!!! OUT: theta = %d !!!!!!!!!!!!!!!!!!!!!!\n", thetaIndex);
	return;
    }
    ++thetaIndex;
    
    if( phiIndex >= plPCurr ) {
        //printf("!!!!!!!!!!!!!!!!!!!!! OUT: phi = %d !!!!!!!!!!!!!!!!!!!!!!\n", phiIndex);
        return;
    }

    //printf("(%7d, %7d, %7d), %d, %d, %d, %d\n", patchIndex, phiIndex, thetaIndex, extraPointsLen, zeroIndex, plPCurr, plTCurr);
    // read what you'll need:
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
     	inputField[extraIndex] = temp[((thetaIndex + extraPoints.at[extraIndex]) * thetaStride) + (phiIndex * phiStride) + patchIndex];
    	
	if((i % 10000) == 0) {
	    //printf("thread %d: point %d index = %d, CC = %f\n", i, extraIndex, extraPoints.at[extraIndex], inputField[extraIndex].x);
	    //printf("thread %d: inputField[%d] = temp[%d][%d][%d] (%f)....(%f)\n", i, extraIndex, thetaIndex + extraPoints.at[extraIndex], 
	    //       phiIndex, patchIndex, inputField[extraIndex].x, CC.at[extraIndex]);
    	}
    }
    
    int P1 = -extraPoints.at[0];
    // in (-1) based indexation, Odd phy indices covered here are: -1,1,3,...,((PLp(L)- 1) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 1) * 2)
    int outputPhiIndex = ((phiIndex /**/- P1) * 2) /*- 1*/;
    int outputPhiStride = phiStride;
    int outputThetaStride = (plPNext) * outputPhiStride;
    // in (1) based indexation, Odd theta indices covered here are: 1,3,5,...,((PLt(L)- 2) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 2) * 2) - 2
    int outputThetaIndex = ((thetaIndex - P1) * 2) /*- 1*/;
    
    if( outputPhiIndex < 0 ) {
    	printf("bi = %d, ti = %d, i = %d, outputPhi = %d\n", blockIdx.x, threadIdx.x, i, outputPhiIndex);
    	return;
    }
    if( outputPhiIndex >= ((plPCurr * 2) - 5) ) {
    	return;
    }
    ////////////////// calculate and write odd-theta output field:
    absoluteIndex = (outputThetaIndex * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex;
    e_f[absoluteIndex] = inputField[zeroIndex];
    
    if(i < 4) {
    	printf("tempr(%d, %d, %d) = %f, %f, %f\n", patchIndex, phiIndex, thetaIndex, inputField[zeroIndex].x, inputField[zeroIndex].y, inputField[zeroIndex].z);
    	printf("e_f(%d, %d, %d ---> %d) = %f, %f, %f\n", patchIndex, outputPhiIndex, outputThetaIndex, absoluteIndex, e_f[absoluteIndex].x, e_f[absoluteIndex].y, e_f[absoluteIndex].z);
    }
  

    if(/*(i % 10000) ==*/ 0) {
    	printf("thread %d: inputField[%d] = temp[%d][%d][%d] (%f)....(%f)\n(%7d, %7d, %7d) e_f[%d] = %f (%d)\n",
               i, zeroIndex, thetaIndex + extraPoints.at[zeroIndex],
               phiIndex, patchIndex, inputField[zeroIndex].x, CC.at[zeroIndex],  
	       patchIndex, outputPhiIndex, outputThetaIndex, absoluteIndex, inputField[zeroIndex].x, zeroIndex);
    }
	
    // point at even-theta output field point: 
    ++outputThetaIndex;
    // initialize:
    outputField << 0.0;
    // calculate output field point:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    absoluteIndex = (outputThetaIndex * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex;
    e_f[absoluteIndex] = outputField;
    if(i < 4) {
    	printf("tempr(%d, %d, %d) = %f, %f, %f\n", patchIndex, phiIndex, thetaIndex, inputField[zeroIndex].x, inputField[zeroIndex].y, inputField[zeroIndex].z);
    	printf("e_f(%d, %d, %d ---> %d) = %f, %f, %f\n", patchIndex, outputPhiIndex, outputThetaIndex, absoluteIndex, e_f[absoluteIndex].x, e_f[absoluteIndex].y, e_f[absoluteIndex].z);
    }
  

    //__syncthreads();

    return;
    
    // here, all theta-odd_phi in output e_f[] have been written by all threads. time for theta-even_phi 
    // calculation, done from and to output e_f[]. bginning with first half of outpu-theta range:
    
    //outputThetaIndex = thetaIndex;
    --outputThetaIndex = thetaIndex;
        

    // in (1) based indexation, even theta indices covered here are: 2,4,6,...,(PLt(L)* 2) - 6 
    // => in zero based indexation, the above translates to: 1,3,5,...,(PLp(L) * 2) - 7
    
    //outputPhiIndex = phiIndex * 2 + 1;
    ++outputPhiIndex;
    
    // read what you'll need:
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = e_f[(outputThetaIndex * outputThetaStride) + 
	(((outputPhiIndex - 1) + (2 * extraPoints.at[extraIndex])) * outputPhiStride) + patchIndex];
    }
    // initialize:
    outputField << 0.0;
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    e_f[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;
    return;

    // now to the second half of output-theta range:
    outputThetaIndex = thetaIndex + plTCurr;
    // outputPhiIndex remains the same. read what you'll need:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = temp[(outputThetaIndex * outputThetaStride) + 
	(((outputPhiIndex - 1) + (2 * extraPoints.at[extraIndex])) * outputPhiStride) + patchIndex];
    }
    // initialize:
    outputField << 0.0;
    // calculate:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    e_f[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;
}

__global__ void interp_4_phase_seg_2_kernel(double3 *e_f_out, double3* e_f,
				      int totalPatches, int plPCurr, int plTCurr, 
			 	      int plPNext, int plTNext, ExtraPointsData extraPoints, 
				      int extraPointsLen, int zeroIndex, CCData CC)
{
    int i((blockIdx.x * blockDim.x) + threadIdx.x);

    int absoluteIndex;
    int phiStride(totalPatches);
    int thetaStride(totalPatches * plPCurr); 
	
    int patchIndex(i % totalPatches);
    int phiIndex((i / phiStride));
    int thetaIndex(i / thetaStride);

    double3 inputField[MAX_EXTRA_POINTS];
    double3 outputField;
       
    // TBD: accommodate for non-zero lower-bounds as well:
    if( thetaIndex >= (plTCurr - 1) ) {
        //printf("!!!!!!!!!!!!!!!!!!!!! OUT: theta = %d !!!!!!!!!!!!!!!!!!!!!!\n", thetaIndex);
	return;
    }
    ++thetaIndex;
    
    if( phiIndex >= plPCurr ) {
        //printf("!!!!!!!!!!!!!!!!!!!!! OUT: phi = %d !!!!!!!!!!!!!!!!!!!!!!\n", phiIndex);
        return;
    }

    int P1 = -extraPoints.at[0];
    // in (-1) based indexation, Odd phy indices covered here are: -1,1,3,...,((PLp(L)- 1) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 1) * 2)
    int outputPhiIndex = ((phiIndex /**/- P1) * 2) /*- 1*/;
    int outputPhiStride = phiStride;
    int outputThetaStride = (plPNext) * outputPhiStride;
    // in (1) based indexation, Odd theta indices covered here are: 1,3,5,...,((PLt(L)- 2) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 2) * 2) - 2
    int outputThetaIndex = ((thetaIndex - P1) * 2) /*- 1*/;
    
    if( outputPhiIndex < 0 ) {
    	printf("bi = %d, ti = %d, i = %d, outputPhi = %d\n", blockIdx.x, threadIdx.x, i, outputPhiIndex);
	return;
    }

    if( outputPhiIndex >= ((plPCurr * 2) - 5) ) {
    	return;
    }

    //return;
    
    // here, all theta-odd_phi in output e_f[] have been written by all threads. time for theta-even_phi 
    // calculation, done from and to output e_f[]. bginning with first half of outpu-theta range:
    
    //outputThetaIndex = thetaIndex;
    --outputThetaIndex;
    
    if( outputThetaIndex < 0 ) {
    	printf("bi = %d, ti = %d, i = %d, outputTheta = %d\n", blockIdx.x, threadIdx.x, i, outputThetaIndex);
 
	return;
    }
        

    // in (1) based indexation, even theta indices covered here are: 2,4,6,...,(PLt(L)* 2) - 6 
    // => in zero based indexation, the above translates to: 1,3,5,...,(PLp(L) * 2) - 7
    
    //outputPhiIndex = phiIndex * 2 + 1;
    ++outputPhiIndex;
    
    // read what you'll need:
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = e_f[(outputThetaIndex * outputThetaStride) + 
	(((outputPhiIndex - 1) + (2 * extraPoints.at[extraIndex])) * outputPhiStride) + patchIndex];
    }

    // initialize:
    outputField << 0.0;
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    //e_f_out[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;
    e_f_out[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = 
    e_f[((outputThetaIndex) * outputThetaStride) + ((outputPhiIndex - 1)* outputPhiStride) + patchIndex];

    // now to the second half of output-theta range:
    outputThetaIndex = thetaIndex + plTCurr;
    // outputPhiIndex remains the same. read what you'll need:
    
    //if( blockIdx.x == 0 ) {
    //	printf("bi = %d, ti = %d, i = %d, outputPhi = %d\n", blockIdx.x, threadIdx.x, i, outputPhiIndex);
    //}
    return;
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	inputField[extraIndex] = e_f[(outputThetaIndex * outputThetaStride) + 
	(((outputPhiIndex - 1) + (2 * extraPoints.at[extraIndex])) * outputPhiStride) + patchIndex];
    }
    // initialize:
    outputField << 0.0;
    // calculate:
    for(int extraIndex = 0; extraIndex <= extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    //e_f_out[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] = outputField;
    e_f_out[((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex] =
    e_f[((outputThetaIndex) * outputThetaStride) + ((outputPhiIndex - 1) * outputPhiStride) + patchIndex];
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

void iterative_4_phase_host_(int *p, int *p1, double *cc, int *ipb, int *ipe, int *plpl, int *pltl, 
                       int *plplm1, int *pltlm1, double *e_f_l, double *temp)
{
    int gridSizeBytes(3 * MAX_GRID_FLAT_LEN * sizeof(double));
    double *d_temp(0);
    double *d_e_f_l(0);
    double *d_e_f_l_out(0);
 
    cudaMalloc(&d_temp, gridSizeBytes);
    cudaMalloc(&d_e_f_l, gridSizeBytes);
    cudaMalloc(&d_e_f_l_out, gridSizeBytes);

    cudaMemcpy(d_temp, temp, gridSizeBytes, cudaMemcpyHostToDevice); 
    //cudaMemcpy(d_e_f_l, e_f_l, gridSizeBytes, cudaMemcpyHostToDevice);
    
    int patches(0), elements(0);
    dim3 threadsPerBlock, blocksPerGrid;
    ExtraPointsData extraPoints;
    CCData CC;

    for(int i = 0; i < 4; i++)
    {
	extraPoints.at[i] = i-1;
        CC.at[i] = cc[i];
    }

    patches = (*ipe) - (*ipb) + 1;


    elements = patches * (*plpl) * (*pltl);
    
    threadsPerBlock = 256;
    blocksPerGrid = (elements + (threadsPerBlock.x - 1)) / threadsPerBlock.x;
    
    std::cout << "launching phase4 seg1 with " << patches << " patches, " << *plpl << " phi-indices, " << *pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(double) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    
    interp_4_phase_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((double3 *) d_temp, (double3 *) d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC);
    
    /*
    cudaDeviceSynchronize();    

    std::cout << "launching phase4 seg2 with " << patches << " patches, " << *plpl << " phi-indices, " << *pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(double) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    
    interp_4_phase_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((double3 *) d_e_f_l_out, (double3 *) d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC);
    */
    //cudaMemcpy(temp, d_temp, gridSizeBytes, cudaMemcpyDeviceToHost); 
    cudaMemcpy(e_f_l, d_e_f_l, gridSizeBytes, cudaMemcpyDeviceToHost);

    cudaFree(d_temp);
    cudaFree(d_e_f_l);
    cudaFree(d_e_f_l_out);
}

void external_processing_i_(int *n, int **pn)
{
    external_processing_imp(*pn, n);
}

void external_processing_f_(int *n, double **pf)
{
    external_processing_imp(*pf, n);
}

}


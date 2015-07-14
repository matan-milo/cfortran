#include <stdio.h>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <math.h>
#include <ctime>
#include "/usr/local/cuda-6.5/targets/x86_64-linux/include/cuda_runtime_api.h"
#include "/usr/local/cuda-6.5/targets/x86_64-linux/include/nvToolsExt.h"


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
#define TILE_SIZE 16
#define MAX_GRID_DIM_LEN 0x10000

#ifdef SINGLE_PRECISION_INTERP
typedef float real;
typedef float3 real3;
#else
typedef double real;
typedef double3 real3;
#endif

struct ExtraPointsData 
{
    int at[MAX_EXTRA_POINTS];
};

struct CCData
{
    real at[MAX_EXTRA_POINTS];
};

__device__ real3& operator +=(real3 &lhs, real3 rhs)
{
    lhs.x += rhs.x;
    lhs.y += rhs.y;
    lhs.z += rhs.z;

    return lhs;
}

__device__ real3 operator *(real3 &lhs, real rhs)
{
    real3 result;    

    result.x = lhs.x * rhs;
    result.y = lhs.y * rhs;
    result.z = lhs.z * rhs;

    return result;
}

__device__ real3& operator <<(real3 &lhs, real rhs)
{
    lhs.x = rhs;
    lhs.y = rhs;
    lhs.z = rhs;

    return lhs;
}

__global__ void interp_4_phase_seg_1_kernel(real3 *temp, real3* e_f,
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

    real3 inputField[MAX_EXTRA_POINTS];
    real3 outputField;
       
     // TBD: accommodate for non-zero lower-bounds as well:
    if( thetaIndex >= (plTCurr - 1) ) {
	return;
    }
    ++thetaIndex;
    
    if( phiIndex >= plPCurr ) {
        return;
    }

    // read what you'll need:
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
     	inputField[extraIndex] = temp[((thetaIndex + extraPoints.at[extraIndex]) * thetaStride) + (phiIndex * phiStride) + patchIndex];
    }
    
    int P1 = -extraPoints.at[0];
    // in (-1) based indexation, Odd phy indices covered here are: -1,1,3,...,((PLp(L)- 1) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 1) * 2)
    int outputPhiIndex = ((phiIndex + 1/**/- P1) * 2) /*- 1*/;
    int outputPhiStride = phiStride;
    int outputThetaStride = (plPNext + 4) * outputPhiStride;
    // in (1) based indexation, Odd theta indices covered here are: 1,3,5,...,((PLt(L)- 2) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 2) * 2) - 2
    int outputThetaIndex = ((thetaIndex - P1) * 2) /*- 1*/;
    
    if( outputPhiIndex < 0 ) {
    	return;
    }
    if( outputPhiIndex >= ((plPCurr * 2) - 5 + 4) ) {
	return;
    }
    ////////////////// calculate and write odd-theta output field:
    absoluteIndex = (outputThetaIndex * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex;
    e_f[absoluteIndex] = inputField[zeroIndex];
    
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
}

__global__ void interp_4_phase_seg_2_kernel(real3 *e_f_out, real3* e_f,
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

    real3 inputField[MAX_EXTRA_POINTS];
    real3 outputField;
       
    // TBD: accommodate for non-zero lower-bounds as well:
    if( thetaIndex >= (plTCurr - 1) ) {
	return;
    }
    ++thetaIndex;
    
    if( phiIndex >= plPCurr ) {
        return;
    }

    int P1 = -extraPoints.at[0];
    // in (-1) based indexation, Odd phy indices covered here are: -1,1,3,...,((PLp(L)- 1) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 1) * 2)
    int outputPhiIndex = ((phiIndex/**/- P1) * 2) /*- 1*/;
    int outputPhiStride = phiStride;
    int outputThetaStride = (plPNext + 4) * outputPhiStride;
    // in (1) based indexation, Odd theta indices covered here are: 1,3,5,...,((PLt(L)- 2) * 2) - 1 
    // => in zero based indexation, the above translates to: 0,2,4,...,((PLp(L) - 2) * 2) - 2
    int outputThetaIndex = ((thetaIndex - P1) * 2) /*- 1*/;
    
    if( outputPhiIndex < 0 ) {
	return;
    }

    outputPhiIndex += 3;

    if( outputPhiIndex >= (((plPCurr * 2) - 5) + 2)) {
    	return;
    }

    if( outputThetaIndex < 0 ) {
	return;
    }
        
    // in (1) based indexation, even theta indices covered here are: 2,4,6,...,(PLt(L)* 2) - 6 
    // => in zero based indexation, the above translates to: 1,3,5,...,(PLp(L) * 2) - 7
    
    // read what you'll need:
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	int neighborPhiIndex = ((outputPhiIndex - 1) + (2 * extraPoints.at[extraIndex]));
        neighborPhiIndex += (neighborPhiIndex / (plPNext + 4));
        

	absoluteIndex = (outputThetaIndex * outputThetaStride) +
        (neighborPhiIndex * outputPhiStride) + patchIndex;
	
	inputField[extraIndex] = e_f[absoluteIndex];
    }
    // initialize:
    outputField << 0.0;
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    absoluteIndex = ((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex;
    e_f_out[absoluteIndex] = outputField;

    outputThetaIndex++;
    // read what you'll need:
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	absoluteIndex = (outputThetaIndex * outputThetaStride) +
        (((outputPhiIndex - 1) + (2 * extraPoints.at[extraIndex])) * outputPhiStride) + patchIndex;
	inputField[extraIndex] = e_f[absoluteIndex];
    }
    // initialize:
    outputField << 0.0;
    for(int extraIndex = 0; extraIndex < extraPointsLen; extraIndex++) {
    	outputField += inputField[extraIndex] * CC.at[extraIndex];
    }
    // write it:
    absoluteIndex = ((outputThetaIndex) * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex;
    e_f_out[absoluteIndex] = outputField;
}

__global__ void interp_4_phase_seg_3_kernel(real3 *e_f_out, real3* e_f,
				      int totalPatches, int plPCurr, int plTCurr, int packFactor)
{
    //if( (blockIdx.y  == 0) && (threadIdx.y == 0) && (threadIdx.x == 0) ) {
    //	printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! top of column \n");
    //}
    
    int patchIndex = (blockIdx.x * TILE_SIZE) + threadIdx.x;

    int flatPhiOffset = ((MAX_GRID_DIM_LEN - 1) * TILE_SIZE * packFactor * (patchIndex / (totalPatches * packFactor)));

    patchIndex %= totalPatches;

    int flatPhiIndex = flatPhiOffset + (((blockIdx.y * TILE_SIZE) + threadIdx.y) * packFactor) + (threadIdx.x / totalPatches);
    int phiIndex = flatPhiIndex % (plPCurr/* + 4*/);
    
    int thetaIndex = flatPhiIndex / (plPCurr/* + 4*/);

    __shared__ real3 efTile[TILE_SIZE][TILE_SIZE + 1];

    int tileX = threadIdx.x;//patchIndex % 16;
    int tileY = threadIdx.y;//flatPhiIndex % 16;

    int srcThetaStride = (plPCurr + 4) * totalPatches;
    int srcIndex = (thetaIndex * srcThetaStride) + ((phiIndex + 2) * totalPatches) + patchIndex;

    //if( (blockIdx.y  == 0) && (threadIdx.y == 3) && (threadIdx.x == 4) ) {
    //	printf("!!!!!!!!!!!!!!!!!!!!!!!!!! blockIdx.x = %d, blockIdx.y = %d, flatPhiOffset = %d, patchIndex = %d, tileX = %d, tileY = %d\n", blockIdx.x, 
	//blockIdx.y, flatPhiOffset, patchIndex, tileX, tileY);
    //}
    
    efTile[tileY][tileX] = e_f[srcIndex];

    __syncthreads();

    // identity transform, as a sanity check to the operations done so far in this kernel,
    // to be replaced with actual transpose:

    /*
    int dstThetaStride = (plPCurr) * totalPatches;
    int dstIndex = (thetaIndex * dstThetaStride) + ((phiIndex) * totalPatches) + patchIndex;
    */

    // for the actual transpose, we will have:
    // firstPatch = ((BlockIdx.x * TILE_SIZE) * packFactor)
    // firstFlatPhi = ((BlockIdx.y * TILE_SIZE) * packFactor)
    // patchStride = plPCurr * plTCurr
    // outPatchIdx = (firstPatch +) threadIdx.y / packFactor // if (packFactor > 1), then we will have TILE_SIZE*packFactor threads per patch.
    // outFlatPhiIdx = (firstFlatPhi +) threadIdx.x + (TILE_SIZE / totalPatches) * (threadIdx.y % packFactor) // for same reason as above.

    // and so, dstIndex = (outPatchIdx * patchStride) + outflatPhiIdx

    // now the corresponding indices into efTile are calculated:
    // inTileX = outPatchIdx + ((TILE_SIZE / totalPatches) * ((outFlatPhi % totalPatches) * totalPatches)
    // inTileY = (outFlatPhi / packFactor)

    int firstPatch = (blockIdx.x * TILE_SIZE) % (totalPatches /*  * packFactor*/);
    int firstFlatPhi = flatPhiOffset + (blockIdx.y * TILE_SIZE) * packFactor;
    int patchStride = plPCurr * plTCurr;
    int outPatchIdx = threadIdx.y / packFactor;
    int outFlatPhiIdx = threadIdx.x + ((TILE_SIZE) * (threadIdx.y % packFactor));
    int dstIndex = ((firstPatch + outPatchIdx) * patchStride) + (firstFlatPhi + outFlatPhiIdx);
    
    if( (outFlatPhiIdx + firstFlatPhi) >= (plPCurr * plTCurr)) {
    	return;
    }

    tileX = outPatchIdx + (((TILE_SIZE & (~totalPatches)) / totalPatches) / packFactor) * ((outFlatPhiIdx % totalPatches) * totalPatches);
    tileY = outFlatPhiIdx / packFactor;
    
    //if( (blockIdx.y == 0) && (threadIdx.x <= 11) && (threadIdx.y <= 1)) {
    //	printf("(%d, %d)------------------------------\noutPatch: %d, outFlatPhi: %d, dstIndex: %d, tileX: %d, tileY: %d\n", 
    //	       threadIdx.x, threadIdx.y, outPatchIdx, outFlatPhiIdx, dstIndex, tileX, tileY);
    //}
 
    e_f_out[dstIndex] = efTile[tileY][tileX]; 

    //if( (blockIdx.y  == 0) && (threadIdx.y == 3) && (threadIdx.x == 4) ) {
    //	printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!  tileX: %d, tileY: %d, output written to %d\n", tileX, tileY, dstIndex);
    //}
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////

// TBD: 
// 1. device error handling.
// 2. ASSERT on log2 of patches.
// 3. account for ((totalPatches < TILE_SIZE) && (totalPatches != 4)), although not realistic. 

extern "C" 
{

void add_prof_marker_(int *ordinal)
{
    std::stringstream s;
  
    s << "user-inserted marker, index: " << *ordinal << std::endl;
    nvtxRangePushA(s.str().c_str());
    nvtxRangePop();
}

void iterative_4_phase_host_(int *p, int *p1, real *cc, int *ipb, int *ipe, int *plpl, int *pltl, 
                       int *plplm1, int *pltlm1, real *e_f_l, real *temp, int *tile_size, int *threads_factor)
{
    int gridSizeBytes(3 * MAX_GRID_FLAT_LEN * sizeof(real));
    int devRc;
    real *d_temp(0);
    real *d_e_f_l(0);
    real *d_e_f_l_out(0);
    double gpuTotalTime(0);
    clock_t startClock, endClock;
    clock_t globalStartClock, globalEndClock;

    globalStartClock = clock();
    startClock = clock();

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    cudaMalloc(&d_temp, gridSizeBytes);
    cudaMalloc(&d_e_f_l, gridSizeBytes);
    cudaMalloc(&d_e_f_l_out, gridSizeBytes);
    
    endClock = clock();
    double devAllocTime = double(endClock - startClock) / CLOCKS_PER_SEC;

    startClock = clock();

    cudaMemcpy(d_temp, temp, gridSizeBytes, cudaMemcpyHostToDevice); 
    //cudaMemcpy(d_e_f_l, e_f_l, gridSizeBytes, cudaMemcpyHostToDevice);

    endClock = clock();
    double memAccessTime = double(endClock - startClock) / CLOCKS_PER_SEC;
    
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

    if( (*threads_factor < 2) || (*threads_factor > 16) ) {
        std::cout << "ilegal value of threads_factor. abort!" << std::endl;
        return;
    }

    if( (*tile_size != 8) && (*tile_size != 16) ) {
        std::cout << "ilegal value of tile_size. abort!" << std::endl;
        return;
    }

    threadsPerBlock = *threads_factor * 32;

    blocksPerGrid = (elements + (threadsPerBlock.x - 1)) / threadsPerBlock.x;
    /*
    std::cout << "launching phase4 seg1 with " << patches << " patches, " << *plpl << " phi-indices, " << 
	*pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    */
    startClock = clock();

    interp_4_phase_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((real3 *) d_temp, (real3 *) d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC);

    devRc = cudaGetLastError();
    if(devRc) {
	printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    }
    /**/
    cudaDeviceSynchronize();    

    endClock = clock();
    gpuTotalTime += double(endClock - startClock) / CLOCKS_PER_SEC;
    /*
    std::cout << "launching phase4 seg2 with " << patches << " patches, " << *plpl << " phi-indices, " << 
	*pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    */
    startClock = clock();

    interp_4_phase_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((real3 *) d_e_f_l, (real3 *) d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC);

    devRc = cudaGetLastError();
    if(devRc) {
	printf("kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    }
    
    cudaDeviceSynchronize();    

    endClock = clock();
    gpuTotalTime += double(endClock - startClock) / CLOCKS_PER_SEC;

    elements = patches * (*plplm1 + 4) * (*pltlm1); // inc theta to accommodate for margins?
    
    threadsPerBlock.x = TILE_SIZE;//4;
    threadsPerBlock.y = TILE_SIZE; 
    blocksPerGrid.x = (patches + TILE_SIZE - 1) / TILE_SIZE;
    
    blocksPerGrid.y = (((*plplm1/* + 4*/) * (*pltlm1)) + TILE_SIZE - 1) / TILE_SIZE;

    //int totalThreads = blocksPerGrid.y * blocksPerGrid.x;// * threadsPerBlock.x * threadsPerBlock.y;
    int packFactor = max(TILE_SIZE / patches, 1);
    
    blocksPerGrid.y = (blocksPerGrid.y + packFactor - 1) / packFactor;

    // corrections for cases where grid y dimension exceeds limit:
    blocksPerGrid.x *= (blocksPerGrid.y / (MAX_GRID_DIM_LEN - 1)) + 1;
    blocksPerGrid.y = min((MAX_GRID_DIM_LEN - 1), blocksPerGrid.y);

    /**/
    std::cout << "launching phase4 seg3 with " << patches << " patches, " << *plplm1 << " phi-indices, " << 
	*pltlm1 <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl << 
	"total threads: " << blocksPerGrid.y << " packFactor: " << packFactor << std::endl;
   
    startClock = clock();

    interp_4_phase_seg_3_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((real3 *) d_e_f_l_out, (real3 *) d_e_f_l, patches, *plplm1, *pltlm1, packFactor);

    devRc = cudaGetLastError();
    if(devRc) {
	printf("kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    }

    cudaDeviceSynchronize();

    endClock = clock();
    gpuTotalTime += double(endClock - startClock) / CLOCKS_PER_SEC;
    
    //cudaMemcpy(temp, d_temp, gridSizeBytes, cudaMemcpyDeviceToHost); 
    startClock = clock();

    cudaMemcpy(e_f_l, d_e_f_l_out, gridSizeBytes, cudaMemcpyDeviceToHost);

    endClock = clock();
    memAccessTime += double(endClock - startClock) / CLOCKS_PER_SEC;
    
    startClock = clock();

    cudaFree(d_temp);
    cudaFree(d_e_f_l);
    cudaFree(d_e_f_l_out);

    endClock = clock();

    devAllocTime += double(endClock - startClock) / CLOCKS_PER_SEC;

    printf("-------- timing statistics: --------\n");
    printf("device allocation total: %f\n", devAllocTime);
    printf("host-device memory access total: %f\n", memAccessTime);
    printf("kernerl launch + gpu processing total: %f\n", gpuTotalTime);

    globalEndClock = clock();
    double globalTotalTime = double(globalEndClock - globalStartClock) / CLOCKS_PER_SEC;
    printf("global processing total: %f\n", globalTotalTime);
    printf("------------------------------------\n");
}

// The actual real-time call that replaces the fortran iterative_4_phase() version. 
// Atfer returning, d_e_f_l_out will contain data equivalent to the contents of E_f_1i/E_f_lr 
// in the CPU version. Call once for real and once for imaginary.

// Parameter list:
// p - the P parameter from mod_data_interpol.f95
// p1 - the P1 parameter from mod_data_interpol.f95
// CC - the CC parameter from mod_interpol.f95 
// ipb - patches first index, as in mod_config_patches.f95
// ipe - patches last index, as in mod_config_patches.f95
// plpl - current level phi indices count, as in mod_config_obs.f95
// pltl - current level theta indices count , as in mod_config_obs.f95
// plplm1 - next (i.e. L-1) level phi indices count, as in mod_config_obs.f95
// pltlm1 - next (i.e. L-1) level theta indices count , as in mod_config_obs.f95
// d_e_f_l_out: device memory containing results. must be pre-allocated to the same size as E_F_1r in driver.
// d_e_f_l: device memory for intermediate results, must be pre-allocated to the same size as E_F_1r in driver.
// d_temp: device memory containing input as in tempr/tempi argumets to interative_4_phase CPU version.

void iterative_4_phase_host_rt_(int *p, int *p1, real *cc, int *ipb, int *ipe, int *plpl, int *pltl, 
                       int *plplm1, int *pltlm1, real *d_e_f_l_out, real *d_e_f_l, real *d_temp, int *tile_size, int *threads_factor)
{
    int patches(0), elements(0);
    dim3 threadsPerBlock, blocksPerGrid;
    ExtraPointsData extraPoints;
    CCData CC;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    for(int i = 0; i < 4; i++)
    {
	extraPoints.at[i] = i-1;
        CC.at[i] = cc[i];
    }

    patches = (*ipe) - (*ipb) + 1;


    elements = patches * (*plpl) * (*pltl);


    for(int i = 0; i < 4; i++)
    {
        extraPoints.at[i] = i-1;
        CC.at[i] = cc[i];
    }

    patches = (*ipe) - (*ipb) + 1;


    elements = patches * (*plpl) * (*pltl);

    if( (*threads_factor < 2) || (*threads_factor > 16) ) {
        std::cout << "ilegal value of threads_factor. abort!" << std::endl;
        return;
    }

    if( (*tile_size != 8) && (*tile_size != 16) ) {
        std::cout << "ilegal value of tile_size. abort!" << std::endl;
        return;
    }

    threadsPerBlock = *threads_factor * 32;

    blocksPerGrid = (elements + (threadsPerBlock.x - 1)) / threadsPerBlock.x;
    /*
    std::cout << "launching phase4 seg1 with " << patches << " patches, " << *plpl << " phi-indices, " << 
	*pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    */
    interp_4_phase_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((real3 *) d_temp, (real3 *) d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC);

    int devRc = cudaGetLastError();
    if(devRc) {
	printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    }
    
  /**/
    cudaDeviceSynchronize();    
    /*
    std::cout << "launching phase4 seg2 with " << patches << " patches, " << *plpl << " phi-indices, " << 
	*pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    */
    interp_4_phase_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((real3 *) d_e_f_l, (real3 *) d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC);

    devRc = cudaGetLastError();
    if(devRc) {
	printf("seg 2 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    }
    
    cudaDeviceSynchronize();    

    elements = patches * (*plplm1 + 4) * (*pltlm1); // inc theta to accommodate for margins?
    
    threadsPerBlock.x = TILE_SIZE;
    threadsPerBlock.y = TILE_SIZE; 
    blocksPerGrid.x = (patches + TILE_SIZE - 1) / TILE_SIZE;
    
    blocksPerGrid.y = (((*plplm1/* + 4*/) * (*pltlm1)) + TILE_SIZE - 1) / TILE_SIZE;
    
    int totalThreads = blocksPerGrid.y * blocksPerGrid.x;// * threadsPerBlock.x * threadsPerBlock.y;
    int packFactor = max(TILE_SIZE / patches, 1);
    
    blocksPerGrid.y = (blocksPerGrid.y + packFactor - 1) / packFactor;
    /*
    std::cout << "launching phase4 seg3 with " << patches << " patches, " << *plplm1 << " phi-indices, " << 
	*pltlm1 <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl <<
	"total threads: " << totalThreads << " packFactor: " << packFactor << std::endl;
    */
    interp_4_phase_seg_3_kernel<<<blocksPerGrid, threadsPerBlock>>> 
    	((real3 *) d_e_f_l_out, (real3 *) d_e_f_l, patches, *plplm1, *pltlm1, packFactor);

    devRc = cudaGetLastError();
    if(devRc) {
	printf("seg 3 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    }

    printf("kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    cudaDeviceSynchronize();    
}

}


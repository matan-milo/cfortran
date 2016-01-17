#include <stdio.h>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <math.h>
#include <ctime>
#include <limits>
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

#define MAX_GRID_FLAT_LEN 20000000
#define TILE_SIZE_Y 16
#define TILE_SIZE_X 16
#define MIN_GRID_DIM_LEN 50000

#ifdef SINGLE_PRECISION_INTERP
typedef float real;
typedef float2 real2;
typedef float3 real3;
#else
typedef double real;
typedef double2 real2;
typedef double3 real3;
#endif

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

struct cmplx3
{
    real2 x;
    real2 y;
    real2 z;
};

__device__ real scalarProduct(real3 &lhs, real3 &rhs)
{
    real result(0);

    result += lhs.x * rhs.x;
    result += lhs.y * rhs.y;
    result += lhs.z * rhs.z;

    return result;
}

__global__ void agregation_seg_1_kernel(real3 *e_f_1r, 
                                 real3 *e_f_1i,
                                 real3 *cen_pat_ccar1,
                                 real3 *I_grid_rhat_ip1,
                                 real3 *tempr, 
                                 real3 *tempi,
				 int ipb, int ipe, 
			 	 int plp, int plt,
                                 int plp0, int plt0,
				 int iColt, 
				 int currLevel,
				 int nLevels,
                                 real k0)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int totalPatches = ipe - ipb + 1;

    int patchStride(plt * plp);
    int thetaStride(plp); 
	
    int patchIndex(i / patchStride);
    int outPatchIndex(0), currPatch(0);
    int thetaIndex((i / thetaStride) % plt);
    int phiIndex(i % plp);

    real3 rTmp, iTmp, efrTmp, efiTmp;
    real3 rHat, cntr;
    real scalF(0);
    real rDepthTrans(0), iDepthTrans(0);
       
    // each thread is to handle 4 adjacent patches of finer level:
    if( patchIndex > (totalPatches/4 - 1) ) {
	return;
    }
    
    outPatchIndex = patchIndex;
    patchIndex *= 4;

    rHat = I_grid_rhat_ip1[iColt*(nLevels + 1)*plp0*plt0 + (currLevel-1)*plp0*plt0 + thetaIndex*plp0 + phiIndex];
    /*
    if( isnan(rHat.x) || isnan(rHat.y) || isnan(rHat.z) ) {
        printf("NAN!!!! patch %d, theta %d, rHat = (%f, %f, %f)\n", patchIndex, thetaIndex, rHat.x, rHat.y, rHat.z);
        rHat << 0;
    }
    if( isinf(rHat.x) || isinf(rHat.y) || isinf(rHat.z) ) {
        printf("INF!!!! patch %d, theta %d, rHat = (%f, %f, %f)\n", patchIndex, thetaIndex, rHat.x, rHat.y, rHat.z);
        rHat << 0;
    }
    */
    //rHat << 0;

    rTmp << 0;
    iTmp << 0;  
    for(int ip = 0; ip < 4; ip++) {
        currPatch = patchIndex + ip;
        
        //cntr << 0;
        cntr = cen_pat_ccar1[(ipb + currPatch - 1)*nLevels + currLevel - 1];

        scalF = scalarProduct(rHat, cntr);
        scalF *= k0;

        rDepthTrans = cos(scalF);    
        efrTmp = e_f_1r[(currPatch * patchStride) + (thetaIndex * thetaStride) + phiIndex];
        //sincos(scalF, &iDepthTrans, &rDepthTrans);
        iDepthTrans = sin(scalF);    
        efiTmp = e_f_1i[(currPatch * patchStride) + (thetaIndex * thetaStride) + phiIndex];
        /*
        */
        rTmp.x += (efrTmp.x * rDepthTrans) - (efiTmp.x * iDepthTrans); 
        rTmp.y += (efrTmp.y * rDepthTrans) - (efiTmp.y * iDepthTrans); 
        rTmp.z += (efrTmp.z * rDepthTrans) - (efiTmp.z * iDepthTrans); 

        iTmp.x += (efrTmp.x * iDepthTrans) + (efiTmp.x * rDepthTrans); 
        iTmp.y += (efrTmp.y * iDepthTrans) + (efiTmp.y * rDepthTrans); 
        iTmp.z += (efrTmp.z * iDepthTrans) + (efiTmp.z * rDepthTrans); 
        //rTmp += cntr;
	//iTmp = rHat;
    }

    tempr[(outPatchIndex * patchStride) + (thetaIndex * thetaStride) + phiIndex] = rTmp;
    tempi[(outPatchIndex * patchStride) + (thetaIndex * thetaStride) + phiIndex] = iTmp;
}


__global__ void agregation_seg_2_kernel(real3 *tempr_in, 
                                 real3 *tempi_in,
                                 real3 *tempr_out,
                                 real3 *tempi_out,
				 int totalPatches, 
			 	 int plp, int plt,
				 int packFactor,
				 int packed)
{
    //int totalPatches(ipe - ipb + 1);
    int patchStride(plt * plp);
    //int thetaStride(plp);
    int patchOffset(blockIdx.y * blockDim.y);
    int angleOffset(((blockIdx.z * MIN_GRID_DIM_LEN) + blockIdx.x) * blockDim.x * ((1 - packed) + packFactor)) ;
   
    //if( (blockIdx.x > 0) /*|| (blockIdx.y != 0)*/ ) {
    //	return;
    //}
 
    int patchIndex(threadIdx.y % totalPatches);
    int angleIndex((blockDim.x * (threadIdx.y / totalPatches))+ threadIdx.x);
    //int phiOffset(angleIndex % plp);
    //int thetaOffset(angleIndex / plp);

    //if( ((angleOffset + angleIndex) / plp)  >= plt ) {
    //    return;
    //}

    __shared__ real3 efTile[TILE_SIZE_Y][TILE_SIZE_X + 1];

    int tileWriteX(/*threadIdx.x*/((1 - packed) * angleIndex) + (packed * (angleIndex / packFactor)));
    int tileWriteY(/*threadIdx.y*/(patchIndex % blockDim.y) + (packed * ((angleIndex % packFactor) * totalPatches)));
    real3 temprOut, tempiOut, tempIn;

    //tempIn.x = patchOffset + patchIndex;
    //tempIn.y = (angleOffset + angleIndex) % plp;
    //tempIn.z = (angleOffset + angleIndex) / plp;

    tempIn = tempr_in[((patchOffset + patchIndex) * patchStride) + (angleOffset + angleIndex)];
    efTile[tileWriteY][tileWriteX] = tempIn;
    __syncthreads();
    temprOut = efTile[threadIdx.x][threadIdx.y];
    __syncthreads();
    
    //tempIn.x = (threadIdx.y * blockDim.y) + threadIdx.x;
    //tempIn.y = blockIdx.x;
    //tempIn.z = blockIdx.y;

    int dstIndex(((angleOffset + (threadIdx.y * ((1 - packed) + packFactor))/*angleIndex*/ + (threadIdx.x / totalPatches)) * totalPatches) + 
                 patchOffset + (threadIdx.x % totalPatches)/*patchIndex*/  /*(threadIdx.y * blockDim.x) + threadIdx.x*/);
     
    tempIn = tempi_in[((patchOffset + patchIndex) * patchStride) + (angleOffset + angleIndex)];
    efTile[tileWriteY][tileWriteX] = tempIn;
    __syncthreads();
    tempiOut = efTile[threadIdx.x][threadIdx.y];

    if( dstIndex > ((plt * plp * totalPatches) - 1) ) {
        return;
    }

    //temprOut.x = patchOffset + patchIndex;
    //temprOut.y = (angleOffset + angleIndex) % plp;
    //temprOut.z = (angleOffset + angleIndex) / plp;

    tempr_out[dstIndex] = temprOut;

    //tempiOut.x = (threadIdx.y * blockDim.y) + threadIdx.x;
    //tempiOut.y = blockIdx.x;
    //tempiOut.z = blockIdx.y;
    
    tempi_out[dstIndex] = tempiOut;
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

void agregation_(real **d_e_f_1r,
                 real **d_e_f_1i,
                 real **d_cent_patch_ccar1,
                 real **d_I_grid_rhat_ip1,
                 real **d_tempr,
                 real **d_tempi,
#if 1
                 real **d_tempr_out,
                 real **d_tempi_out,
#endif
                 long long *ipb, long long *ipe,
                 long long *plp, long long *plt,
                 long long *plp0, long long *plt0,
                 long long *iColt_in, long long *currLevel,
                 long long *nLevels,
                 real *k0)
{
    long long patches(0), elements(0), blocks(0), iColt(0);
    dim3 threadsPerBlock, blocksPerGrid;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    iColt = *iColt_in - 1;

    patches = ((*ipe) - (*ipb) + 1) / 4;

    elements = patches * (*plp) * (*plt);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching phase5 seg1 with " << patches << " patches, " << *plp << " phi-indices, " << 
	*plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    std::cout <<  " d_e_f_1r: " << *d_e_f_1r << std::endl;
    std::cout <<  " d_e_f_1i: " << *d_e_f_1i << std::endl;
    std::cout <<  " d_cent_patch_ccar1: " << *d_cent_patch_ccar1 << std::endl;
    std::cout <<  " d_I_grid_rhat_ip1: " << *d_I_grid_rhat_ip1 << std::endl;
    std::cout <<  " d_tempr: " << *d_tempr << std::endl;
    std::cout <<  " d_tempi: " << *d_tempi << std::endl;
    std::cout <<  " ipb: " << *ipb << std::endl;
    std::cout <<  " ipe: " << *ipe << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    std::cout <<  " plp0: " << *plp0 << std::endl;
    std::cout <<  " plt0: " << *plt0 << std::endl;
    std::cout <<  " iColt: " << iColt << std::endl;
    std::cout <<  " currLevel: " << *currLevel << std::endl;
    std::cout <<  " nLevels: " << *nLevels << std::endl;
    std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1)<<  " k0: " << *k0 << std::endl;

    agregation_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> ((real3 *) *d_e_f_1r, 
         (real3 *) *d_e_f_1i, 
         (real3 *) *d_cent_patch_ccar1, 
         (real3 *) *d_I_grid_rhat_ip1, 
         (real3 *) *d_tempr, 
         (real3 *) *d_tempi, 
         *ipb, *ipe, 
         *plp, *plt,
         *plp0, *plt0,
         iColt,
         *currLevel, 
         *nLevels,
         *k0);

    long long devRc = cudaGetLastError();
    //if(devRc) {
	printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
  /**/
    cudaDeviceSynchronize();    
#if 1
    if( patches < 4 ) {
        return;
    }

    long long packFactor(TILE_SIZE_Y / patches);
    long long packed((packFactor * patches) / TILE_SIZE_Y);

    threadsPerBlock.x = TILE_SIZE_X;
    threadsPerBlock.y = TILE_SIZE_Y;
    blocksPerGrid.y = (patches + TILE_SIZE_Y - 1) / TILE_SIZE_Y;

    blocks = ((*plp * *plt) + TILE_SIZE_Y - 1);
    blocksPerGrid.x = min(((int) blocks / TILE_SIZE_X), MIN_GRID_DIM_LEN);
    blocksPerGrid.z = ((blocks / TILE_SIZE_X) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN;

    std::cout << "launching phase5 seg2 with " << patches << " patches, " << *plp << " phi-indices, " <<
        *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << " X " << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y << " X " << blocksPerGrid.z << " blocks" << std::endl;

    std::cout <<  " d_tempr: " << *d_tempr << std::endl;
    std::cout <<  " d_tempi: " << *d_tempi << std::endl;
    std::cout <<  " d_tempr_out: " << *d_tempr_out << std::endl;
    std::cout <<  " d_tempi_out: " << *d_tempi_out << std::endl;
    std::cout <<  " totalPatches: " << patches << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    std::cout <<  " packFactor: " << packFactor << std::endl;
    std::cout <<  " packed: " << packed << std::endl;
    
    agregation_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> ((real3 *) *d_tempr,
         (real3 *) *d_tempi,
         (real3 *) *d_tempr_out,
         (real3 *) *d_tempi_out,
         patches,
         *plp, *plt,
         packFactor, packed);

    devRc = cudaGetLastError();
    //if(devRc) {
	printf("seg 2 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
    
  /**/
    cudaDeviceSynchronize();    

#endif    
}

}

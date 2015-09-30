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

__global__ void integration_seg1(real3 *C_grid_rhat1, 
                                 real3 *real_integrand_prep_J_ip,
                                 real3 *imag_integrand_prep_J_ip,
                                 real3 *rprime_iwi1,
                                 real *M12_surf_sph_obs, 
                                 real *M12_sph_obs_obs,i
                                 real *i_wi
				 int ipb, int ipe, 
			 	 int plp, int plt,
				 int nWi)
{
    int i((blockIdx.x * blockDim.x) + threadIdx.xi);
    int totalPatches = ipe - ipb + 1;

    int absoluteIndex;
    int patchStride(plt * plp);
    int thetaStride(plp); 
	
    int patchIndex(i / patchStride);
    int thetaIndex((i / phiStride) % plt);
    int phiIndex(i % plp);

    real surf[3][3];
    real3 rTmp, iTmp, ru, iu;
    real3 rHat, rPrime;
    real scalC;
    real rDepthTrans, iDepthTrans;
    real rEThta, iEThta;
    real rEPhi, iEPhi, iWi;
    
       
     // TBD: accommodate for non-zero lower-bounds as well:
    if( patchIndex >= (totalPatches - 1) ) {
	return;
    }
    
    //if( thetaIndex >= plt ) {
    //    return;
    //}

    for(int wi = 0; wi < nWi; wi++) {
        rTmp = real_integrand_prep_J_ip[patchIndex][wi];

        surf[0][0] = M12_surf_sph_obs[0][0][thetaIndex][phiIndex];
        ru.x = rTmp.x * surf[0][0];
        surf[0][1] = M12_surf_sph_obs[0][1][thetaIndex][phiIndex];
        ru.y = rTmp.x * surf[0][1];
        surf[0][2] = M12_surf_sph_obs[0][2][thetaIndex][phiIndex];
        ru.z = rTmp.x * surf[0][2];
        iTmp = imag_integrand_prep_J_ip[patchIndex][wi];
        iu.x = iTmp.x * surf[0][0];
        iu.y = iTmp.x * surf[0][1];
        iu.z = iTmp.x * surf[0][2];

        surf[1][0] = M12_surf_sph_obs[1][0][thetaIndex][phiIndex];
        ru.x += rTmp.x * surf[1][0];
        iu.x += iTmp.x * surf[1][0];
        surf[1][1] = M12_surf_sph_obs[1][1][thetaIndex][phiIndex];
        ru.y += rTmp.x * surf[1][1];
        iu.y += iTmp.x * surf[1][1];
        surf[1][2] = M12_surf_sph_obs[1][2][thetaIndex][phiIndex];
        ru.z += rTmp.x * surf[1][2];
        iu.z += iTmp.x * surf[1][2];

        surf[2][0] = M12_surf_sph_obs[2][0][thetaIndex][phiIndex];
        ru.x += rTmp.x * surf[2][0];
        iu.x += iTmp.x * surf[2][0];
        surf[2][1] = M12_surf_sph_obs[1][1][thetaIndex][phiIndex];
        ru.y += rTmp.x * surf[2][1];
        iu.y += iTmp.x * surf[2][1];
        surf[2][2] = M12_surf_sph_obs[2][2][thetaIndex][phiIndex];
        ru.z += rTmp.x * surf[2][2];
        iu.z += iTmp.x * surf[2][2];

        rHat = C_grid_rhat1[thetaIndex][phiIndex];
        rPrime = rprime_iwi1[patchIndex][wi];
        scalC = (rHat.x * rPrime.x) + (rHat.y * rPrime.y) + (rHat.z * rPrime.z);

        sincos(scalC, rDepthTrans + 1, iDepthTrans);

        iWi = i_wi[wi];
        rETheta=rETheta + (ru.x * rDephTrans - iu.x * iDephTrans) * wi(iWi);
        iETheta=iETheta + (rDephTrans * iu.x + ru.x * iDephTrans) * wi(iWi)
        rEPhi=rEPhi + (ru.y * rDephTrans - iu.y * iDephTrans) * wi(iWi)
        iEPhi=iEPhi + (rDephTrans * iu.y + ru.y * iDephTrans) * wi(iWi)
    }

    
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


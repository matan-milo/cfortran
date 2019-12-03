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

__global__ void integration_seg_1_kernel(real3 *C_grid_rhat1, 
                                 real3 *real_integrand_prep_J_ip,
                                 real3 *imag_integrand_prep_J_ip,
                                 real3 *rprime_iwi1,
                                 cmplx3 *uc,
                                 real *M12_surf_sph_obs, 
                                 real *M12_sph_obs_obs,
                                 real *i_wi,
				 int ipb, int ipe, 
			 	 int plp, int plt,
				 int nWi,
                                 real k0)
{
    int i((((50000 * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int totalPatches = ipe - ipb + 1;

    int patchStride(plt * plp);
    int thetaStride(plp); 
	
    int patchIndex(i / patchStride);
    int thetaIndex((i / thetaStride) % plt);
    int phiIndex(i % plp);

    real surf[3][3];
    real3 rTmp, iTmp, ru, iu;
    real3 rHat, rPrime;
    real scalC;
    real rDepthTrans, iDepthTrans;
    real rETheta(0), iETheta(0);
    real rEPhi(0), iEPhi(0), iWi;
    cmplx3 cmplx;
       
     // TBD: accommodate for non-zero lower-bounds as well:
    if( patchIndex > (totalPatches - 1) ) {
	return;
    }
    
    //if( thetaIndex >= plt ) {
    //    return;
    //}

    rTmp.x = 1;
    iTmp.x = 1;
    rTmp.y = 1;
    iTmp.y = 1;
    rTmp.z = 1;
    iTmp.z = 1;
 
    for(int wi = 0; wi < nWi; wi++) {
        rTmp = real_integrand_prep_J_ip[(ipb - 1 + patchIndex) * nWi + wi];

        surf[0][0] = M12_surf_sph_obs[0*3*patchStride + 0*patchStride + thetaIndex*plp + phiIndex];
        ru.x = rTmp.x * surf[0][0];
        surf[0][1] = M12_surf_sph_obs[0*3*patchStride + 1*patchStride + thetaIndex*plp + phiIndex];
        ru.y = rTmp.x * surf[0][1];
        surf[0][2] = M12_surf_sph_obs[0*3*patchStride + 2*patchStride + thetaIndex*plp + phiIndex];
        ru.z = rTmp.x * surf[0][2];
        iTmp = imag_integrand_prep_J_ip[(ipb - 1 + patchIndex) * nWi + wi];
        iu.x = iTmp.x * surf[0][0];
        iu.y = iTmp.x * surf[0][1];
        iu.z = iTmp.x * surf[0][2];

        surf[1][0] = M12_surf_sph_obs[1*3*patchStride + 0*patchStride + thetaIndex*plp + phiIndex];
        ru.x += rTmp.y * surf[1][0];
        iu.x += iTmp.y * surf[1][0];
        surf[1][1] = M12_surf_sph_obs[1*3*patchStride + 1*patchStride + thetaIndex*plp + phiIndex];
        ru.y += rTmp.y * surf[1][1];
        iu.y += iTmp.y * surf[1][1];
        surf[1][2] = M12_surf_sph_obs[1*3*patchStride + 2*patchStride + thetaIndex*plp + phiIndex];
        ru.z += rTmp.y * surf[1][2];
        iu.z += iTmp.y * surf[1][2];

        surf[2][0] = M12_surf_sph_obs[2*3*patchStride + 0*patchStride + thetaIndex*plp + phiIndex];
        ru.x += rTmp.z * surf[2][0];
        iu.x += iTmp.z * surf[2][0];
        surf[2][1] = M12_surf_sph_obs[2*3*patchStride + 1*patchStride + thetaIndex*plp + phiIndex];
        ru.y += rTmp.z * surf[2][1];
        iu.y += iTmp.z * surf[2][1];
        surf[2][2] = M12_surf_sph_obs[2*3*patchStride + 2*patchStride + thetaIndex*plp + phiIndex];
        ru.z += rTmp.z * surf[2][2];
        iu.z += iTmp.z * surf[2][2];

        rHat = C_grid_rhat1[thetaIndex*plp + phiIndex];
        rPrime = rprime_iwi1[(ipb - 1 + patchIndex)*nWi + wi];
        scalC = (rHat.x * rPrime.x) + (rHat.y * rPrime.y) + (rHat.z * rPrime.z);
        scalC *= k0;

        sincos(scalC, &iDepthTrans, &rDepthTrans);

        iWi = i_wi[wi];
        rETheta = rETheta + (ru.x * rDepthTrans - iu.x * iDepthTrans) * iWi;
        iETheta = iETheta + (rDepthTrans * iu.x + ru.x * iDepthTrans) * iWi;
        rEPhi = rEPhi + (ru.y * rDepthTrans - iu.y * iDepthTrans) * iWi;
        iEPhi = iEPhi + (rDepthTrans * iu.y + ru.y * iDepthTrans) * iWi;
    }

    surf[0][0] = M12_sph_obs_obs[0*3*patchStride + 0*patchStride + thetaIndex*plp + phiIndex];
    ru.x =  surf[0][0] * rETheta;
    iu.x =  surf[0][0] * iETheta;
    surf[0][1] = M12_sph_obs_obs[0*3*patchStride + 1*patchStride + thetaIndex*plp + phiIndex];
    ru.y =  surf[0][1] * rETheta;
    iu.y =  surf[0][1] * iETheta;
    surf[0][2] = M12_sph_obs_obs[0*3*patchStride + 2*patchStride + thetaIndex*plp + phiIndex];
    ru.z =  surf[0][2] * rETheta;
    iu.z =  surf[0][2] * iETheta;

    surf[1][0] = M12_sph_obs_obs[1*3*patchStride + 0*patchStride + thetaIndex*plp + phiIndex];
    ru.x += surf[1][0] * rEPhi;
    iu.x += surf[1][0] * iEPhi;
    surf[1][1] = M12_sph_obs_obs[1*3*patchStride + 1*patchStride + thetaIndex*plp + phiIndex];
    ru.y += surf[1][1] * rEPhi;
    iu.y += surf[1][1] * iEPhi;
    surf[1][2] = M12_sph_obs_obs[1*3*patchStride + 2*patchStride + thetaIndex*plp + phiIndex];
    ru.z += surf[1][2] * rEPhi;
    iu.z += surf[1][2] * iEPhi;
    
    cmplx.x.x = ru.x;
    cmplx.x.y = iu.x;
    cmplx.y.x = ru.y;
    cmplx.y.y = iu.y;
    cmplx.z.x = ru.z;
    cmplx.z.y = iu.z;
    
    uc[thetaIndex*plp*totalPatches + phiIndex*totalPatches + patchIndex] = cmplx; 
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

void fnlvl_integration_(real **d_C_grid_rhat1,
                        real **d_uc,
                        real **d_real_integrand_prep_J_ip,
                        real **d_imag_integrand_prep_J_ip,
                        real **d_rprime_iwi1,
                        real **d_M12_surf_sph_obs,
                        real **d_M12_sph_obs_obs,
                        real **d_i_wi,
                        long long *ipb, long long *ipe,
                        long long *plp, long long *plt,
                        long long *nWi,
                        real *k0)
{
    long long patches(0), elements(0), blocks;
    dim3 threadsPerBlock, blocksPerGrid;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    patches = (*ipe) - (*ipb) + 1;

    elements = patches * (*plp) * (*plt);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, 50000);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + 49999) / 50000);
    /*
    std::cout << "launching phase4 seg1 with " << patches << " patches, " << *plpl << " phi-indices, " << 
	*pltl <<" theta indices" << std::endl <<
	"total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
	"block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " blocks" << std::endl;
    */
    std::cout << "launching phase4 seg1 with " << patches << " patches, " << *plp << " phi-indices, " << 
	*plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    std::cout <<  " d_C_grid_rhat1: " << *d_C_grid_rhat1 << std::endl;
    std::cout <<  " d_uc: " << *d_uc << std::endl;
    std::cout <<  " d_real_integrand_prep_J_ip: " << *d_real_integrand_prep_J_ip << std::endl;
    std::cout <<  " d_imag_integrand_prep_J_ip: " << *d_imag_integrand_prep_J_ip << std::endl;
    std::cout <<  " d_rprime_iwi1: " << *d_rprime_iwi1 << std::endl;
    std::cout <<  " d_M12_surf_sph_obs: " << *d_M12_surf_sph_obs << std::endl;
    std::cout <<  " d_i_wi: " << *d_i_wi << std::endl;
    std::cout <<  " ipb: " << *ipb << std::endl;
    std::cout <<  " ipe: " << *ipe << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    std::cout <<  " nWi: " << *nWi << std::endl;
    std::cout <<  " k0: " << *k0 << std::endl;

    integration_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> ((real3 *) *d_C_grid_rhat1, 
         (real3 *) *d_real_integrand_prep_J_ip, 
         (real3 *) *d_imag_integrand_prep_J_ip, 
         (real3 *) *d_rprime_iwi1, 
         (cmplx3 *) *d_uc, 
         *d_M12_surf_sph_obs, 
         *d_M12_sph_obs_obs,
         *d_i_wi,
         *ipb, *ipe, 
         *plp, *plt, 
         *nWi,
         *k0);

    long long devRc = cudaGetLastError();
    //if(devRc) {
	printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
  /**/
    cudaDeviceSynchronize();    
}

}


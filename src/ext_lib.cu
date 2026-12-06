#include <stdio.h>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <math.h>
#include <ctime>
#include <limits>
#include "/usr/local/cuda/include/cuda_runtime_api.h"
#include "/usr/local/cuda/include/nvToolsExt.h"
#include "../unit_test_utils/src/UnitTestUtils.h"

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
#define MAX_LEVELS 10
#define MAX_GRID_FLAT_LEN 20000000
#define TILE_SIZE 16
#define MAX_GRID_DIM_LEN 0x10000
#define TILE_SIZE_Y 16
#define TILE_SIZE_X 16
#define MIN_GRID_DIM_LEN 50000

/*
#ifdef SINGLE_PRECISION_INTERP
typedef float real;
typedef float2 real2;
typedef float3 real3;
#define make_real2 make_float2
#else
typedef double real;
typedef double2 real2;
typedef double3 real3;
#define make_real2 make_double2
#endif
*/

struct ExtraPointsData 
{
    int at[MAX_EXTRA_POINTS];
};

struct PatchIndices 
{
    int at[MAX_LEVELS];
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

__device__ real2 operator *(const real2 &lhs, const real &rhs)
{
    real2 product;

    product = lhs;

    product.x *= rhs;
    product.y *= rhs;


    return product;
}

__device__ real2 operator*(const real2 &lhs, const real2 &rhs)
{
    real r(0), i(0);

    r = (lhs.x * rhs.x) - (rhs.y * lhs.y);
    i = (lhs.x * rhs.y) + (lhs.y * rhs.x);

    real2 product = make_real2(r, i);

    return product;
}

__device__ real2& operator *=(real2 &lhs, const real2 &rhs)
{
    lhs = rhs * lhs;

    return lhs;
}

__device__ real2& operator +=(real2 &lhs, const real2 &rhs)
{
    lhs.x += rhs.x;
    lhs.y += rhs.y;

    return lhs;
}

__device__ real scalarProduct(real3 &lhs, real3 &rhs)
{
    real result(0);

    result += lhs.x * rhs.x;
    result += lhs.y * rhs.y;
    result += lhs.z * rhs.z;

    return result;
}

__device__ real scalarProduct(vect3 &lhs, vect3 &rhs)
{
    real result(0);

    result += lhs.x * rhs.x;
    result += lhs.y * rhs.y;
    result += lhs.z * rhs.z;

    return result;
}

__device__ vect3 operator +(vect3 &lhs, vect3 &rhs)
{
    vect3 result;

    result.x = lhs.x + rhs.x;
    result.y = lhs.y + rhs.y;
    result.z = lhs.z + rhs.z;

    return result;
}

__device__ vect3 operator *(vect3 &lhs, real &rhs)
{
    vect3 result;

    result.x = lhs.x * rhs;
    result.y = lhs.y * rhs;
    result.z = lhs.z * rhs;

    return result;
}

struct cmplx3
{
    real2 x;
    real2 y;
    real2 z;

    __device__ cmplx3& operator = (const cmplx3 &rhs)
    {
        x = rhs.x;
        y = rhs.y;
        z = rhs.z;

        return *this;
    }

    __device__ cmplx3& operator *=(const real2 &rhs)
    {
        x *= rhs;
        y *= rhs;
        z *= rhs;

        return *this;
    }

    __device__ cmplx3& operator +=(const real2 &rhs)
    {
        x += rhs;
        y += rhs;
        z += rhs;

        return *this;
    }

    __device__ cmplx3& operator +=(const cmplx3 &rhs)
    {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;

        return *this;
    }
};

__device__ cmplx3 operator * (const cmplx3 &lhs, const real &rhs)
{
    cmplx3 l = lhs;

    l.x.x *= rhs;
    l.x.y *= rhs;
    l.y.x *= rhs;
    l.y.y *= rhs;
    l.z.x *= rhs;
    l.z.y *= rhs;

    return l;
}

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
    //int thetaStride(plp); 
    
    //int patchIndex(i / patchStride);
    //int thetaIndex((i / thetaStride) % plt);
    //int phiIndex(i % plp);

    int thetaStride(totalPatches * plp);
    int phiStride(totalPatches); 
    
    int thetaIndex(i / thetaStride);
    int phiIndex((i / phiStride) % plp);
    int patchIndex(i % totalPatches);

    real surf[3][3];
    real3 rTmp, iTmp, ru, iu;
    real3 rHat, rPrime;
    real scalC;
    real rDepthTrans, iDepthTrans;
    real rETheta(0), iETheta(0);
    real rEPhi(0), iEPhi(0), iWi;
    cmplx3 cmplx;
       
     // TBD: accommodate for non-zero lower-bounds as well:
    //if( patchIndex > (totalPatches - 1) ) {
    //  return;
    //}
    
    if( thetaIndex >= plt ) {
        return;
    }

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

__global__ void integration_seg_2_kernel(cmplx3 *temp,
                                 cmplx3 *Ucar,
                                 int total_patches,
                                 int plp, int plt)
{
    int theta_stride(plp * total_patches);
    int phi_stride(total_patches);
    int patch_stride(1);
    int patch_idx(blockIdx.x * blockDim.x + threadIdx.x);

    int y_idx((((blockIdx.z * MIN_GRID_DIM_LEN) + blockIdx.y) * blockDim.y) + threadIdx.y);
    int phi_idx(y_idx / plt);
    int theta_idx(y_idx % plt);

    //__shared__ cuDoubleComplex ef_tile_x[TILE_SIZE_Y][TILE_SIZE_X + 1];
    //__shared__ cuDoubleComplex ef_tile_y[TILE_SIZE_Y][TILE_SIZE_X + 1];
    //__shared__ cuDoubleComplex ef_tile_z[TILE_SIZE_Y][TILE_SIZE_X + 1];
    
    //WRONG - for timing only:
    cuDoubleComplex ef_tile_x;
    cuDoubleComplex ef_tile_y;
    cuDoubleComplex ef_tile_z;
    
    int tile_write_x(threadIdx.y);
    int tile_write_y(threadIdx.x);
    int src_idx(theta_idx * theta_stride + phi_idx * phi_stride + patch_idx * patch_stride);

    cmplx3 c_in(temp[src_idx]);

    //ef_tile_x[tile_write_y][tile_write_x] = c_in.x; 
    //ef_tile_y[tile_write_y][tile_write_x] = c_in.y; 
    //ef_tile_z[tile_write_y][tile_write_x] = c_in.z;

    // WRONG! - for timing only:
    ef_tile_x = c_in.x; 
    ef_tile_y = c_in.y; 
    ef_tile_z = c_in.z;
    __syncthreads();

    if( (theta_idx == 1987) && (phi_idx == 1113)) {
        //printf("thread (%d, %d), patch %d, read x value %f + %fi from index: %x\n", threadIdx.x, threadIdx.y, patch_idx, r_in.x, i_in.x, src_idx);
    }
    cmplx3 field_out;

    //field_out.x.x = ef_tile_x[threadIdx.y][threadIdx.x].x;
    //field_out.x.y = ef_tile_x[threadIdx.y][threadIdx.x].y;
    //field_out.y.x = ef_tile_y[threadIdx.y][threadIdx.x].x;
    //field_out.y.y = ef_tile_y[threadIdx.y][threadIdx.x].y;
    //field_out.z.x = ef_tile_z[threadIdx.y][threadIdx.x].x;
    //field_out.z.y = ef_tile_z[threadIdx.y][threadIdx.x].y;

    //WRONG! - for timing only:
    field_out.x.x = ef_tile_x.x;
    field_out.x.y = ef_tile_x.y;
    field_out.y.x = ef_tile_y.x;
    field_out.y.y = ef_tile_y.y;
    field_out.z.x = ef_tile_z.x;
    field_out.z.y = ef_tile_z.y;

    int angle_offset(y_idx - threadIdx.y);
    int patch_offset(patch_idx - threadIdx.x);

    phi_idx = (angle_offset + threadIdx.x) / plt;
    theta_idx = (angle_offset + threadIdx.x) % plt;
    patch_idx = (patch_offset + threadIdx.y);
    theta_stride = 1;
    phi_stride = plt;
    patch_stride = plp * plt;
    
    int dst_idx(patch_idx * patch_stride + phi_idx * phi_stride + theta_idx * theta_stride);

/*
    if( (patch_idx == 2) && (theta_idx == 0) && (phi_idx == 0)) {
        printf("thread (%d, %d), patch %d, phi %d, theta %d, wrote x value %f + %fi to index: %d\n", threadIdx.x, threadIdx.y, patch_idx, phi_idx, theta_idx, field_out.x.x, field_out.x.y, dst_idx);
    }
    else if( dst_idx == 9490 ) {
        printf("thread (%d, %d), patch %d, phi %d, theta %d, wrote x value %f + %fi to index: %d\n", threadIdx.x, threadIdx.y, patch_idx, phi_idx, theta_idx, field_out.x.x, field_out.x.y, dst_idx);
    }
*/
    if( dst_idx > ((plt * plp * total_patches) - 1) ) {
        return;
    }

    if( phi_idx >= plp ) {
        return;
    }

    Ucar[dst_idx] = field_out;
}

__global__ void prep_seg_1_kernel(
         vect3 *d_C_grid_rhat, 
         real3 *d_I_grid_rhat_ip1, 
         long long plp, long long plt,
         long long plp0, long long plt0,
         long long iColt,
         long long nLevels)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int thetaStride(plp);   
    int thetaIndex((i / thetaStride) % plt);
    int phiIndex(i % plp);
    vect3 inGrid;
    real3 outGrid;

    // each thread is to handle 4 adjacent patches of finer level:
    if( thetaIndex > (plt - 1) ) {
    return;
    }
    
    int srcIndex(thetaIndex * plp + phiIndex);
    int dstIndex(/*iColt*(nLevels + 1)*plp0*plt0 + (nLevels)*plp0*plt0 + */thetaIndex*plp0 + phiIndex);

    inGrid = d_C_grid_rhat[srcIndex];
    outGrid.x = inGrid.x;
    outGrid.y = inGrid.y;
    outGrid.z = inGrid.z;
    d_I_grid_rhat_ip1[dstIndex] = outGrid;

    //if((i >= 45) && (i < 55)) {
    //    printf("kernal %d writing value (%f, %f, %f) to dstIndex: %d (%d, %d, %d)\n", i, outGrid.x, outGrid.y, outGrid.z, dstIndex, iColt, thetaIndex, phiIndex);
    //}
}


__global__ void prep_seg_2_kernel(
         real3 *d_I_grid_rhat_ip1, 
         long long plp, long long plt,
         long long plp0, long long plt0,
         //long long iColt,
         //long long nLevels, 
         long long currLevel,
         real dPhi, 
         real dTheta, 
         real phi_offset, 
         long long nPoints)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int thetaStride(plp);   
    int thetaIndex((i / thetaStride) % plt);
    int phiIndex(i % plp);
    real3 outGrid;

    // each thread is to handle 4 adjacent patches of finer level:
    if( thetaIndex > (plt - 1) ) {
    return;
    }
    
    int dstIndex(/*iColt*(nLevels + 1)*plp0*plt0 + (currLevel)*plp0*plt0 + */thetaIndex*plp0 + phiIndex);

    real r(1);
    real phi((phiIndex - nPoints) * dPhi);
    real theta((thetaIndex - nPoints) * dTheta);

    outGrid.x = r * sin(theta) * cos(phi);
    outGrid.y = r * sin(theta) * sin(phi);
    outGrid.z = r * cos(theta);
    d_I_grid_rhat_ip1[dstIndex] = outGrid;

    //if((i >= 45) && (i < 55)) {
    //    printf("kernal %d writing value (%f, %f, %f) to dstIndex: %d\n", i, outGrid.x, outGrid.y, outGrid.z, dstIndex);
    //}
}


__host__ __device__ int gte_32(long long lhs, long long rhs)
{
    long long test(0x0000000100000000);
    
    lhs &= 0xFFFFFFFF;
    rhs &= 0xFFFFFFFF;

    test += lhs;
    test -= rhs;

    test = test >> 32;
    test &= 1;

    return(test);
}

__global__ void prep_seg_3_kernel(
         vect3 *d_cen_pat_ccar_ip, 
         real3 *d_cen_pat_ccar_ip1, 
         PatchIndices ipb, PatchIndices ipe,
         long long nLevels)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int ip(i + 2);
    int level(0);
    vect3 inPatch;
    real3 outPatch;


    //if((i >= 1) && (i < 50)) {
        //printf("%d %d %d %d %d\n", ipb.at[0], ipb.at[1], ipb.at[2], ipb.at[3], ipb.at[4]);
        ////printf("!");
    //}
    // each thread is to handle 4 adjacent patches of finer level:
    if( ip > (ipe.at[nLevels - 1]) ) {
        //printf("!\n");
    return;
    }

    
    for(int l = 0; l < nLevels; ++l) {
        int gt(0), lt(0), hit(0);
        
        gt = gte_32(ip, ipb.at[l]);
        lt = gte_32(ipe.at[l], ip);
        hit = gt & lt;

        level += hit * l;
    }
    
    i++;
    int srcIndex(i);
    int dstIndex(((i) * nLevels) + level);

    inPatch = d_cen_pat_ccar_ip[srcIndex];
    outPatch.x = inPatch.x;
    outPatch.y = inPatch.y;
    outPatch.z = inPatch.z;
    d_cen_pat_ccar_ip1[dstIndex] = outPatch;

    //if((i >= 1) && (i < 50)) {
    //    printf("%d %d %d %d %d", ipb.at[0], ipb.at[1], ipb.at[2], ipb.at[3], ipb.at[4]);
    //    printf("kernal %d writing value (%f, %f, %f) to dstIndex: %d (%d, %d)\n", i, outPatch.x, outPatch.y, outPatch.z, dstIndex, i - 1, level);
    //}
}

__global__ void prep_seg_4_kernel(cmplx3 *temp_in, 
                                 real3 *tempr_out,
                                 real3 *tempi_out,
                 int totalPatches, 
                 int plp, int plt, int iCol)
{
    //int totalPatches(ipe - ipb + 1);
    int patchStride(plt * plp * 1);
    int phiStride(plt * 1);
    int thetaStride(1); //due to iCol dimension
    
    int patchPhiOffset(((blockIdx.z * MAX_GRID_DIM_LEN) + blockIdx.y) * blockDim.y);
    int thetaOffset(blockIdx.x * blockDim.x) ;
   
    int patchPhiIndex(patchPhiOffset + threadIdx.y);
    int thetaIndex(thetaOffset + threadIdx.x);
    
    int patchIndex(patchPhiIndex % totalPatches);
    int phiIndex(patchPhiIndex / totalPatches);
    //int phiOffset(angleIndex % plp);
    //int thetaOffset(angleIndex / plp);

    //if( ((angleOffset + angleIndex) / plp)  >= plt ) {
    //    return;
    //}

    __shared__ real3 temprTile[TILE_SIZE_Y][TILE_SIZE_X + 1];
    __shared__ real3 tempiTile[TILE_SIZE_Y][TILE_SIZE_X + 1];

    int tileWriteX(threadIdx.x);
    int tileWriteY(threadIdx.y);
    cmplx3 tempIn;
    real3 temprOut, tempiOut;

    //tempIn.x = patchOffset + patchIndex;
    //tempIn.y = (angleOffset + angleIndex) % plp;
    //tempIn.z = (angleOffset + angleIndex) / plp;

    tempIn = temp_in[(patchIndex * patchStride) + (phiIndex * phiStride) + (thetaIndex * thetaStride) + iCol];
    
    temprTile[tileWriteY][tileWriteX].x = tempIn.x.x;
    temprTile[tileWriteY][tileWriteX].y = tempIn.y.x;
    temprTile[tileWriteY][tileWriteX].z = tempIn.z.x;

    tempiTile[tileWriteY][tileWriteX].x = tempIn.x.y;
    tempiTile[tileWriteY][tileWriteX].y = tempIn.y.y;
    tempiTile[tileWriteY][tileWriteX].z = tempIn.z.y;
    
    __syncthreads();
    
    temprOut = temprTile[threadIdx.x][threadIdx.y];
    tempiOut = tempiTile[threadIdx.x][threadIdx.y];
    __syncthreads();

    //tempiOut.x = patchIndex;
    //tempiOut.y = phiIndex;
    //tempiOut.z = thetaIndex;
    
    //tempiOut.x = (threadIdx.y * blockDim.y) + threadIdx.x;
    //tempiOut.y = blockIdx.x;
    //tempiOut.z = blockIdx.y;

    thetaStride = plp * totalPatches;
    phiStride = totalPatches;
   
    patchPhiIndex = patchPhiOffset + threadIdx.x;
    thetaIndex = thetaOffset + threadIdx.y;    
    patchIndex = patchPhiIndex % totalPatches;
    phiIndex = patchPhiIndex / totalPatches;

    int dstIndex((thetaIndex * thetaStride) + (phiIndex * phiStride) + patchIndex);
    
    if( dstIndex > ((plt * plp * totalPatches) - 1) ) {
        return;
    }

    //temprOut.x = patchIndex;
    //temprOut.y = phiIndex;
    //temprOut.z = thetaIndex;

    tempr_out[dstIndex] = temprOut;

    //tempiOut.x = (threadIdx.y * blockDim.y) + threadIdx.x;
    //tempiOut.y = blockIdx.x;
    //tempiOut.z = blockIdx.y;
    
    tempi_out[dstIndex] = tempiOut;
}

__global__ void phase_removal_seg_1_kernel(real3 *tempr, 
                 real3 *tempi,
                 real3 *cen_pat_ccar1,
                 real3 *I_grid_rhat_ip1,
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

    int thetaStride(plp*totalPatches); 
    
    int thetaIndex((i / thetaStride));
    int phiIndex((i / totalPatches) % plp);
    int patchIndex(i % totalPatches);

    real3 rTmp, iTmp, efrTmp, efiTmp;
    real3 rHat, cntr;
    real scalF(0);
    real rDepthTrans(0), iDepthTrans(0);
       
    // each thread is to handle 4 adjacent patches of finer level:
    if( thetaIndex > (plt - 1) ) {
    return;
    }
    
    rHat = I_grid_rhat_ip1[/*iColt*(nLevels + 1)*plp0*plt0 + (currLevel)*plp0*plt0 + */thetaIndex*plp0 + phiIndex];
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
    //cntr << 0;
    cntr = cen_pat_ccar1[(ipb + patchIndex - 1)*nLevels + currLevel - 1];

    scalF = scalarProduct(rHat, cntr);
    scalF *= k0;

    rDepthTrans = cos(scalF);    
    efrTmp = tempr[(thetaIndex * thetaStride) + (phiIndex * totalPatches) + patchIndex];
    //sincos(scalF, &iDepthTrans, &rDepthTrans);
    iDepthTrans = -sin(scalF);    
    efiTmp = tempi[(thetaIndex * thetaStride) + (phiIndex * totalPatches) + patchIndex];
    /*
    */
    rTmp.x = (efrTmp.x * rDepthTrans) - (efiTmp.x * iDepthTrans); 
    rTmp.y = (efrTmp.y * rDepthTrans) - (efiTmp.y * iDepthTrans); 
    rTmp.z = (efrTmp.z * rDepthTrans) - (efiTmp.z * iDepthTrans); 

    iTmp.x = (efrTmp.x * iDepthTrans) + (efiTmp.x * rDepthTrans); 
    iTmp.y = (efrTmp.y * iDepthTrans) + (efiTmp.y * rDepthTrans); 
    iTmp.z = (efrTmp.z * iDepthTrans) + (efiTmp.z * rDepthTrans); 
    
    //rTmp = rHat;
    //iTmp = cntr;

    tempr[(thetaIndex * thetaStride) + (phiIndex * totalPatches) + patchIndex] = rTmp;
    tempi[(thetaIndex * thetaStride) + (phiIndex * totalPatches) + patchIndex] = iTmp;
}

__global__ void interp_4_phase_seg_1_kernel(real3 *temp, real3* e_f,
                      int totalPatches, int plPCurr, int plTCurr, 
                      int plPNext, int plTNext, ExtraPointsData extraPoints, 
                      int extraPointsLen, int zeroIndex, CCData CC, real testData)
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
    
    if( outputThetaIndex < 0 ) {
        return;
    }

    if( outputPhiIndex >= ((plPCurr * 2) - 5 + 4)) {
    return;
    }
    ////////////////// calculate and write odd-theta output field:
    absoluteIndex = (outputThetaIndex * outputThetaStride) + (outputPhiIndex * outputPhiStride) + patchIndex;

    if( outputThetaIndex >= plTNext) {
        return;
    }

    //if( absoluteIndex >= (plTNext * plPNext * totalPatches) ) {
    //  printf("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< seg 1 (%d, %d), (%d, %d) : (%d, %d, %d) : %x >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n", 
    //      blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, outputThetaIndex, outputPhiIndex, patchIndex, absoluteIndex);
    //} 
 
    e_f[absoluteIndex] = inputField[zeroIndex];
    //e_f[absoluteIndex].x = (100000 + patchIndex) * testData;
    //e_f[absoluteIndex].y = (200000 + outputPhiIndex) * testData;
    //e_f[absoluteIndex].z = (300000 + outputThetaIndex) * testData;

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

    if( outputThetaIndex >= plTNext ) {
        return;
    }

    //if( absoluteIndex >= (plTNext * plPNext * totalPatches) ) {
    //  printf("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< seg 1 (%d, %d), (%d, %d) : (%d, %d, %d) : %x  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n", 
    //      blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, outputThetaIndex, outputPhiIndex, patchIndex, absoluteIndex);
    //} 

    e_f[absoluteIndex]  = outputField;
    //e_f[absoluteIndex].x = (400000 + patchIndex) * testData;
    //e_f[absoluteIndex].y = (500000 + outputPhiIndex) * testData;
    //e_f[absoluteIndex].z = (600000 + outputThetaIndex) * testData;

    //if((patchIndex == 683) && (outputPhiIndex == 38) && (outputThetaIndex == 93)) {
    //    printf("------------------------------------------------------------------------------\n");
    //    printf("absoluteIndex: %d (%x)\n", absoluteIndex, absoluteIndex);
    //    printf("------------------------------------------------------------------------------\n");
    //}
}

__global__ void interp_4_phase_seg_2_kernel(real3 *e_f_out, real3* e_f,
                      int totalPatches, int plPCurr, int plTCurr, 
                      int plPNext, int plTNext, ExtraPointsData extraPoints, 
                      int extraPointsLen, int zeroIndex, CCData CC, real testData)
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
        //printf("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< seg 2 PHI OVR (%d, %d), (%d, %d) : (%d, %d, %d) : %x >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n", 
        //  blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, outputThetaIndex, outputPhiIndex, patchIndex, absoluteIndex);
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

    if( outputThetaIndex >= (plTNext)) {
        //printf("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< seg 2 THETA OVR (%d, %d), (%d, %d) : (%d, %d, %d) : %x %d >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n", 
        //  blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, outputThetaIndex, outputPhiIndex, patchIndex, absoluteIndex, absoluteIndex);
    return;
    }

    if( absoluteIndex >= (plTNext * (plPNext+4) * totalPatches) ) {
        //printf("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< seg 2 limit (%d, %d), (%d, %d) : (%d, %d, %d) : %x %d >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n", 
        //  blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, outputThetaIndex, outputPhiIndex, patchIndex, absoluteIndex, absoluteIndex);
        return;
    }

    if( (absoluteIndex == 18049023) ) {
    printf("*************************** Hit! patch: %d, theta: %d, phi: %d, absoluteIndex: %d, val: (%f, %f, %f)\n", patchIndex, outputThetaIndex, outputPhiIndex, 
    absoluteIndex, outputField.x, outputField.y, outputField.z);
    }
    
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

    if( outputThetaIndex >= plTNext ) {
    return;
    }

    if( (absoluteIndex == 18049023) ) {
    printf("*************************** Hit! patch: %d, theta: %d, phi: %d, absoluteIndex: %d, val: %f\n", patchIndex, outputThetaIndex, outputPhiIndex, 
    absoluteIndex, outputField);
    }

    //if( absoluteIndex >= (plTNext * plPNext * totalPatches) ) {
    //  printf("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<< seg 2 (%d, %d), (%d, %d) : (%d, %d, %d) : %x >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n", 
    //      blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, outputThetaIndex, outputPhiIndex, patchIndex, absoluteIndex);
    //} 

    e_f_out[absoluteIndex] = outputField;
}

__global__ void interp_4_phase_seg_3_kernel(real3 *e_f_out, real3* e_f,
                      int totalPatches, int plPCurr, int plTCurr, int packFactor, real testData)
{
    //if( (blockIdx.y  == 0) && (threadIdx.y == 0) && (threadIdx.x == 0) ) {
    //  printf("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! top of column \n");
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
    //  printf("!!!!!!!!!!!!!!!!!!!!!!!!!! blockIdx.x = %d, blockIdx.y = %d, flatPhiOffset = %d, patchIndex = %d, tileX = %d, tileY = %d\n", blockIdx.x, 
    //blockIdx.y, flatPhiOffset, patchIndex, tileX, tileY);
    //}
    
    efTile[tileY][tileX] = e_f[srcIndex];

    if( (blockIdx.x  == 63) && (blockIdx.y  == 1067) && (blockIdx.z  == 0) && (threadIdx.x  == 15) && 
    (threadIdx.y  == 7) && (threadIdx.z  == 0) ) {
        printf("*************************  blockIdx: (%d, %d, %d), threadIdx (%d, %d, %d):, input (%f, %f, %f)  read from %d,\n\
        patch: %d, flatPhi: %d, theta: %d, tileX: %d, tileY: %d\n", 
        blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z, efTile[tileY][tileX].x, 
        efTile[tileY][tileX].y, efTile[tileY][tileX].z, srcIndex, 
        patchIndex, phiIndex, thetaIndex, tileX, tileY);
    }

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
   
    if( (firstPatch + outPatchIdx) >= totalPatches ) {
        return;
    }
 
    if( (outFlatPhiIdx + firstFlatPhi) >= (plPCurr * plTCurr) ) {
        return;
    }

    tileX = outPatchIdx + (((TILE_SIZE & (~totalPatches)) / totalPatches) / packFactor) * ((outFlatPhiIdx % totalPatches) * totalPatches);
    tileY = outFlatPhiIdx / packFactor;
    
    //if( (blockIdx.y == 0) && (threadIdx.x <= 11) && (threadIdx.y <= 1)) {
    //  printf("(%d, %d)------------------------------\noutPatch: %d, outFlatPhi: %d, dstIndex: %d, tileX: %d, tileY: %d\n", 
    //         threadIdx.x, threadIdx.y, outPatchIdx, outFlatPhiIdx, dstIndex, tileX, tileY);
    //}
    if( tileX > 15 ) {
        return;
    }
    if( tileX < 0 ) {
        return;
    }
    if( tileY > 15 ) {
        return;
    }
    if( tileY < 0 ) {
        return;
    }
    
    if( (dstIndex >= (plTCurr * plPCurr * totalPatches)) || (dstIndex < 0) ) {
        return;
    }

    e_f_out[dstIndex] = efTile[tileY][tileX]; 

    if( (dstIndex  == 18047454) ) {
        printf("*************************  blockIdx: (%d, %d, %d), threadIdx (%d, %d, %d):, output (%f, %f, %f)  written to %d,\n\
        patch: %d, flatPhi: %d, tileX: %d, tileY: %d\n", 
        blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z, efTile[tileY][tileX].x, 
        efTile[tileY][tileX].y, efTile[tileY][tileX].z, dstIndex, 
        firstPatch + outPatchIdx, firstFlatPhi + outFlatPhiIdx, tileX, tileY);
    }
}

__global__ void grid_obs_kernel(vect3 *grid_obs, 
                                int plp, int plt,
                                real d_th, real d_phi,
                                int np, int phi_offset)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);

    int thetaStride(plp);

    int thetaIndex((i / thetaStride));
    int phiIndex(i % plp);

    if( thetaIndex >= plt ) {
        return;
    }

    vect3 cart;

    real theta = d_th * (thetaIndex - np);
    real phi = (d_phi * (phiIndex - np)) + phi_offset;

    real r(1);
    cart.x = r * sin(theta) * cos(phi);
    cart.y = r * sin(theta) * sin(phi);
    cart.z = r * cos(theta);
    
    grid_obs[(thetaIndex * plp) + phiIndex] = cart;

    if((thetaIndex == 3) && (phiIndex < 10) ) {
        printf("writing grid coordinates for theta: %d, phi %d:, value: (%f, %f, %f) to index: %d\n", 
        thetaIndex, phiIndex, cart.x, cart.y, cart.z, (thetaIndex * plp) + phiIndex);
    }

    if((thetaIndex == 2) && (phiIndex > (plp - 10)) ) {
        printf("writing grid coordinates for theta: %d, phi %d:, value: (%f, %f, %f) to index: %d\n", 
        thetaIndex, phiIndex, cart.x, cart.y, cart.z, (thetaIndex * plp) + phiIndex);
    }
}

__global__ void translate_origin_kernel(vect3 *grid_obs,
                                cmplx3 *field,
                                vect3 transl_vec, 
                                int plt, int plp,
                                real k0)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);

    int thetaStride(plp);

    int thetaIndex((i / thetaStride));
    int phiIndex(i % plp);

    if( thetaIndex >= plt ) {
        return;
    }
 
    real scal_real, scal_imag;
    vect3 grid_vec = grid_obs[(thetaIndex * thetaStride) + phiIndex];
    cmplx3 field_element = field[(thetaIndex * thetaStride) + phiIndex];
    real scal(scalarProduct(grid_vec, transl_vec));
    
    scal *= k0;
    sincos(scal, &scal_imag, &scal_real);
    scal_imag *= -1;
    real2 phase_shift = make_real2(scal_real, scal_imag);

    //real2 elementx = field_element.x;
    //real2 elementy = field_element.y;
    //real2 elementz = field_element.z;

    field_element *= phase_shift;

    field[(thetaIndex * thetaStride) + phiIndex] = field_element;
    //field[(thetaIndex * thetaStride) + phiIndex].y =  phase_shift;//field_element;
    //field[(thetaIndex * thetaStride) + phiIndex].z =  phase_shift;//field_element;

    if((i == 1547) || (i == 67992) ) {
    /*
        real2 a = make_real2(0.2385, 0.9212);
        real2 b = make_real2(0.6211, -0.4821);
        cmplx3 c;
        c.x = b;
        c.y = b;
        c.z = b;
        c *= a;
 

        printf("(%f + %f) * (%f + %f) = (%f + %f)\n", a.x, a.y, b.x, b.y, c.x.x, c.x.y);
        */
        printf("scalar product (%3.10f, %3.10f, %3.10f) * (%3.10f, %3.10f, %3.10f) : %3.10f\n", 
               grid_vec.x, grid_vec.y, grid_vec.z, transl_vec.x, transl_vec.y, transl_vec.z, scal/k0);
        printf("(%3.10f + %3.10fi) * (%3.10f + %3.10fi) = (%3.10f + %3.10fi)\n", 
               phase_shift.x, phase_shift.y, field_element.x.x, field_element.x.y, field_element.x.x, field_element.x.y);
        printf("(%f + %fi) * (%f + %fi) = (%f + %fi)\n", 
              phase_shift.x, phase_shift.y, field_element.y.x, field_element.y.y, field_element.y.x, field_element.y.y);
        printf("(%f + %fi) * (%f + %fi) = (%f + %fi)\n", 
              phase_shift.x, phase_shift.y, field_element.z.x, field_element.z.y, field_element.z.x, field_element.z.y);
    }
}

__global__ void single_interp_01_kernel(cmplx3 *field_coarse,
                                cmplx3 *field_mid,
                                real *cc_theta,
                                int *interp_theta_lut,
                                int plp_coarse, int plt_fine,
                                int division_factor,
                                int p, int p1)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int theta_index(i / plp_coarse);
    int phi_index(i % plp_coarse);

    if( theta_index >= plt_fine ) {
        return;
    }
    
    int it(interp_theta_lut[theta_index * 3 + 0]);
    int interp_factor(interp_theta_lut[theta_index * 3 + 1]);
    int coarse_theta_index(interp_theta_lut[theta_index * 3 + 2]);
    int cc_stride = division_factor - 1;//p + p1 + 1;

    field_mid[(theta_index * plp_coarse) + phi_index]  = field_coarse[(coarse_theta_index * plp_coarse) + phi_index] * ((real)(1 - interp_factor));
    
//if( i < 100 ) {
    //    printf("%d) it: %d, interp_factor: %d, coarse_theta_index = %d\n", i, it, interp_factor, coarse_theta_index); 
    //}

    for(int m = -p1; m <= p; m++) {
        field_mid[(theta_index * plp_coarse) + phi_index] += 
            field_coarse[((coarse_theta_index + m) * plp_coarse) + phi_index] * ((real) ((cc_theta[((m + p1) * cc_stride) + it - 1]))) *  ((real) interp_factor);
    }
}

__global__ void single_interp_02_kernel(cmplx3 *field_mid,
                                cmplx3 *field_fine,
                                real *cc_phi,
                                int *interp_phi_lut,
                                int plp_coarse, int plp_fine, int plt_fine,
                                int division_factor,
                                int p, int p1)
{
    int i((((MIN_GRID_DIM_LEN * blockIdx.y) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int theta_index(i / plp_fine);
    int phi_index(i % plp_fine);

    if( theta_index >= plt_fine ) {
        return;
    }

    int it(interp_phi_lut[phi_index * 3 + 0]);
    int interp_factor(interp_phi_lut[phi_index * 3 + 1]);
    int coarse_phi_index(interp_phi_lut[phi_index * 3 + 2]);
    int cc_stride = division_factor - 1;//p + p1 + 1;

    field_fine[(theta_index * plp_fine) + phi_index]  = field_mid[(theta_index * plp_coarse) + coarse_phi_index] * ((real)(1 - interp_factor));

    for(int m = -p1; m <= p; m++) {
        //field_mid[(theta_index * plp_coarse) + phi_index] += make_real2(i * interp_factor, -i * interp_factor);
        //if(i == 2) {
        //    for(int k = 0; k < 30; k++) {
        //        for(int l = 0; l < 4;l++) {
        //            printf("cc_equal_theta[%d, %d] = %f\n", k, l, cc_theta[k * 4 + l]);
        //        }
        //    }
        //    printf("m: %d, cc_theta[%d] = %f\n",m ,((it - 1) * cc_stride) + m + p1, cc_theta[((it - 1) * cc_stride) + m + p1]);
        //} 
        /*      
        */
        if( i < 10 ) {
        /*
        printf("writing field_f[%d, %d] (%d)\n", theta_index, phi_index, (theta_index * plp_coarse) + phi_index);
    printf("reading from field_c[%d, %d] (%d) = (%f, %f)\n", coarse_theta_index + m + p1, phi_index, 
            ((coarse_theta_index + m + p1) * plp_coarse) + phi_index, 
        field_coarse[((coarse_theta_index + m + p1) * plp_coarse) + phi_index].x.x,
            field_coarse[((coarse_theta_index + m) + p1 * plp_coarse) + phi_index].x.y);
            printf("coefficient from cc_equal_1[%d, %d] (%d) = %f\n", (it - 1), m + p1, ((m + p1) * cc_stride) + it - 1, cc_theta[((m + p1) * cc_stride) + it - 1]);    
        */
        }
        field_fine[(theta_index * plp_fine) + phi_index] += 
            field_mid[((theta_index) * plp_coarse) + coarse_phi_index + m] * ((real) ((cc_phi[((m + p1) * cc_stride) + it - 1]))) *  ((real) interp_factor);
    }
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

    rHat = I_grid_rhat_ip1[/*iColt*(nLevels + 1)*plp0*plt0 + (currLevel-1)*plp0*plt0 + */thetaIndex*plp0 + phiIndex];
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
    //  return;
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


__global__ void interp_finalize_kernel(real3 *tempr,
                                 real3 *tempi,
                                 cmplx3 *Ucar,
                                 int total_patches,
                                 int plp, int plt)
{
    int theta_stride(plp * total_patches);
    int phi_stride(total_patches);
    int patch_stride(1);
    int theta_idx(blockIdx.y * blockDim.y + threadIdx.y);

    if( theta_idx >= plt ) {
        return;
    }

    int x_idx((((blockIdx.z * MIN_GRID_DIM_LEN) + blockIdx.x) * blockDim.x) + threadIdx.x);
    int phi_idx(x_idx / total_patches);
    int patch_idx(x_idx % total_patches);

    __shared__ cuDoubleComplex ef_tile_x[TILE_SIZE_Y][TILE_SIZE_X + 1];
    __shared__ cuDoubleComplex ef_tile_y[TILE_SIZE_Y][TILE_SIZE_X + 1];
    __shared__ cuDoubleComplex ef_tile_z[TILE_SIZE_Y][TILE_SIZE_X + 1];
    
    int tile_write_x(threadIdx.y);
    int tile_write_y(threadIdx.x);
    int src_idx(theta_idx * theta_stride + phi_idx * phi_stride + patch_idx * patch_stride);

    real3 r_in(tempr[src_idx]);
    real3 i_in(tempi[src_idx]);

    ef_tile_x[tile_write_y][tile_write_x] = make_cuDoubleComplex(r_in.x, i_in.x); 
    ef_tile_y[tile_write_y][tile_write_x] = make_cuDoubleComplex(r_in.y, i_in.y); 
    ef_tile_z[tile_write_y][tile_write_x] = make_cuDoubleComplex(r_in.z, i_in.z);

    __syncthreads();

    if( (theta_idx == 1987) && (phi_idx == 1113)) {
        printf("thread (%d, %d), patch %d, read x value %f + %fi from index: %x\n", threadIdx.x, threadIdx.y, patch_idx, r_in.x, i_in.x, src_idx);
    }
    ///////////////////////////////////////////////////////////////////////////////////////////////////////////
    /*
    theta_stride = 1;
    phi_stride = plt;
    patch_stride = plp*plt;

    theta_idx = blockIdx.y * blockDim.y + threadIdx.x;
    int y_idx((((blockIdx.z * MIN_GRID_DIM_LEN) + blockIdx.x) * blockDim.x) + threadIdx.y);
    patch_idx = y_idx % total_patches;
    phi_idx = y_idx / total_patches;
    */
    cmplx3 field_out;

    field_out.x.x = ef_tile_x[threadIdx.x][threadIdx.y].x;
    field_out.x.y = ef_tile_x[threadIdx.x][threadIdx.y].y;
    field_out.y.x = ef_tile_y[threadIdx.x][threadIdx.y].x;
    field_out.y.y = ef_tile_y[threadIdx.x][threadIdx.y].y;
    field_out.z.x = ef_tile_z[threadIdx.x][threadIdx.y].x;
    field_out.z.y = ef_tile_z[threadIdx.x][threadIdx.y].y;
    
    int dst_idx(patch_idx * patch_stride + phi_idx * phi_stride + theta_idx * theta_stride);

    if( (theta_idx == 1987) && (phi_idx == 1113)) {
        printf("thread (%d, %d), patch %d, phi %d, theta %d, wrote x value %f + %fi to index: %x\n", threadIdx.x, threadIdx.y, patch_idx, phi_idx, theta_idx, field_out.x.x, field_out.x.y, dst_idx);
    }

    if( dst_idx > ((plt * plp * total_patches) - 1) ) {
        return;
    }

    Ucar[dst_idx] = field_out;
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////

// TBD: 
// 1. device error handling.
// 2. ASSERT on log2 of patches.
// 3. account for ((totalPatches < TILE_SIZE) && (totalPatches != 4)), although not realistic. 

extern "C" 
{

const uint32_t colors[] = { 0x0000ff00, 0x000000ff, 0x00ffff00, 0x00ff00ff, 0x0000ffff, 0x00ff0000, 0x00ffffff };
const int num_colors = sizeof(colors)/sizeof(uint32_t);

#define PUSH_RANGE(name,cid) { \
    int color_id = cid; \
    color_id = color_id%num_colors;\
    nvtxEventAttributes_t eventAttrib = {0}; \
    eventAttrib.version = NVTX_VERSION; \
    eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE; \
    eventAttrib.colorType = NVTX_COLOR_ARGB; \
    eventAttrib.color = colors[color_id]; \
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII; \
    eventAttrib.message.ascii = name; \
    nvtxRangePushEx(&eventAttrib); \
}

#define POP_RANGE nvtxRangePop();


void add_prof_marker_(long long *ordinal)
{
    std::stringstream s;
  
    s << *ordinal;
    nvtxRangePushA(s.str().c_str());
    nvtxRangePop();
}

void begin_prof_range_(long long *ordinal)
{
    std::stringstream s;
 
    //cudaSetDevice(0);
 
    s << "" << *ordinal;
    PUSH_RANGE(s.str().c_str(), 3);
}

void end_prof_range_(long long *ordinal)
{
    POP_RANGE;
}


void begin_prof_range(const char *name)
{
    PUSH_RANGE(name, 3);
}

void end_prof_range(const char *name)
{
    POP_RANGE;
}

void fnlvl_integration_(real **d_C_grid_rhat1,
                        real **d_uc,
                        real **d_uc_out,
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
    int dev_id;
    dim3 threadsPerBlock, blocksPerGrid;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    cudaSetDevice(1);
    cudaGetDevice(&dev_id);
    std::cout << "GPU DEVICE ID: " << dev_id << std::endl;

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
    std::cout << "launching integration seg1 with " << patches << " patches, " << *plp << " phi-indices, " << 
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

    cudaError_t devRc = cudaGetLastError();
    //if(devRc) {
    printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
  /**/
    cudaDeviceSynchronize();    

    threadsPerBlock.x = TILE_SIZE_X;
    threadsPerBlock.y = TILE_SIZE_Y;
    blocksPerGrid.x = (patches + TILE_SIZE_X - 1) / TILE_SIZE_X;

    blocks = ((*plp * *plt) + TILE_SIZE_Y - 1);
    blocksPerGrid.y = min(((int) blocks / TILE_SIZE_Y), MIN_GRID_DIM_LEN);
    blocksPerGrid.z = ((blocks / TILE_SIZE_Y) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN;

    std::cout << "launching inegraion seg2 with " << patches << " patches, " << *plp << " phi-indices, " <<
        *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << " X " << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y << " X " << blocksPerGrid.z << " blocks" << std::endl;

    std::cout <<  " d_uc: " << *d_uc << std::endl;
    std::cout <<  " d_uc_out: " << *d_uc_out << std::endl;
    std::cout <<  " totalPatches: " << patches << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    /*
    */
    integration_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> ((cmplx3 *) *d_uc,
         (cmplx3 *) *d_uc_out,
         patches,
         *plp, *plt);
    devRc = cudaGetLastError();
    printf("integration seg2 kernel launch returned %s\n", cudaGetErrorString(devRc));
    
    cudaDeviceSynchronize();    
}


void iterative_0_phase_seg_1_(vect3 **d_cen_pat_ccar,
                 vect3 **d_C_grid_rhat,
                 real **d_cen_pat_ccar1,
                 real **d_I_grid_rhat_ip1,
                 long long *ipb, long long *ipe,
                 long long *plp, long long *plt,
                 long long *iColt_in,
                 long long *nLevels,
                 real *ang_phi,
                 real *ang_theta,
                 real *phi_offset,
                 long long *nPoints)
{
    long long patches(0), elements(0), blocks(0), iColt(0);
    dim3 threadsPerBlock, blocksPerGrid;
    //real dPhi(0), dTheta(0);
    PatchIndices ipb_local, ipe_local;    

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    std::cout <<  " d_cen_pat_ccar: " << *d_cen_pat_ccar << std::endl;
    std::cout <<  " d_C_grid_rhat: " << *d_C_grid_rhat << std::endl;
    std::cout <<  " d_cen_pat_ccar1: " << *d_cen_pat_ccar1 << std::endl;
    std::cout <<  " d_I_grid_rhat_ip1: " << *d_I_grid_rhat_ip1 << std::endl;
    std::cout <<  " ipb: " << ipb[0] << std::endl;
    std::cout <<  " ipe: " << ipe[0] << std::endl;
    std::cout <<  " plp: " << plp[0] << std::endl;
    std::cout <<  " plt: " << plt[0] << std::endl;
    std::cout <<  " iColt: " << iColt_in[0] - 1 << std::endl;
    std::cout <<  " nLevels: " << *nLevels << std::endl;
    std::cout <<  " ang_phi: " << *ang_phi << std::endl;
    std::cout <<  " ang_theta: " << *ang_theta << std::endl;
    std::cout <<  " phi_offset: " << *phi_offset << std::endl;
    std::cout <<  " nPoints: " << *nPoints << std::endl;
    /*
    long long hostOffset(0);
    long long devOffset((iColt * (*nLevels + 1) * ((plt)[0]) * ((plp)[0]) * 3) + 
        (*nLevels * ((plt)[0]) * ((plp)[0]) * 3));
    size_t totalBytes(((plt)[5]) * ((plp)[5]) * 3 * 8); 
    real *dst = *d_I_grid_rhat_ip1 + devOffset;

    std::cout << "launching direct copy of: " << totalBytes << " bytes from C_grid_rhat level: " << *nLevels; 
    std::cout << " from host offset: " << hostOffset << " to device offset: " << devOffset << std::endl;
    std::cout << "destination: " << dst << std::endl; 
    cudaMemcpy(*d_I_grid_rhat_ip1 + devOffset, C_grid_rhat + hostOffset, totalBytes, cudaMemcpyHostToDevice);
    */

    iColt = iColt_in[0] - 1;
    //patches = ((*ipe) - (*ipb) + 1) / 4;
    elements = (*plp) * (*plt);
    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching phase0 seg1 with " << patches << *plp << " phi-indices, " << 
    *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;
    /* 
    */
    prep_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> ( 
         (vect3 *) *d_C_grid_rhat, 
         (real3 *) *d_I_grid_rhat_ip1, 
         plp[*nLevels], plt[*nLevels],
         plp[0], plt[0],
         iColt,
         *nLevels);

    long long devRc = cudaGetLastError();
    //if(devRc) {
    printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
    cudaDeviceSynchronize();
    /*
    for(long long level = (*nLevels - 1); level >= 0; level--) {
        iColt = iColt ^ 1;
        dPhi = *ang_phi / (plp[level] - 1 - (2 * (*nPoints)));
        dTheta = *ang_theta / (plt[level] - 1 - (2 * (*nPoints))); 
        //patches = ((*ipe) - (*ipb) + 1) / 4;
        elements = (plp[level]) * (plt[level]);
        threadsPerBlock = 256;

        blocks = elements + (threadsPerBlock.x - 1);
        blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
        blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

        std::cout << "launching phase0 seg2 with iColt: " << iColt << ", " << plp[level] << " phi-indices, " << 
        plt[level] << " theta indices " << std::endl;
        std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;
        std::cout << "dPhi: " << dPhi << ", dTheta: " << dTheta << std::endl;
        prep_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> ( 
            (real3 *) *d_I_grid_rhat_ip1, 
            plp[level], plt[level],
            plp[0], plt[0],
            iColt,
            *nLevels,
            level,
            dPhi, 
            dTheta,
            *phi_offset,
            *nPoints);

        devRc = cudaGetLastError();
        //if(devRc) {
        printf("seg 2 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
        //}
        cudaDeviceSynchronize();
    }
    */
    patches = ipe[*nLevels];
    elements = patches;
    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching phase0 seg3 with " << patches  << " patches" << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;
   
    for(int i = 0; i < *nLevels; ++i) {
        ipb_local.at[i] = ipb[i + 1];
        ipe_local.at[i] = ipe[i + 1];

        std::cout << "ipb_local[" << i << "] : " << ipb_local.at[i] << ", ipe_local[" << i << "] : " << ipe_local.at[i] << std::endl;
    }
    prep_seg_3_kernel<<<blocksPerGrid, threadsPerBlock>>> ( 
         (vect3 *) *d_cen_pat_ccar, 
         (real3 *) *d_cen_pat_ccar1, 
         ipb_local, ipe_local,
         *nLevels);
    /* 
    */
    devRc = cudaGetLastError();
    //if(devRc) {
    printf("seg 3 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
    cudaDeviceSynchronize();    
}

void iterative_0_phase_seg_2_(cmplx3 **d_Ucar,
                 real **d_tempr,
                 real **d_tempi,
                 long long *plp, long long *plt,
                 long long *ipb, long long *ipe,
                 long long *iColt_in,
                 long long *nLevels)
{
    long long patches(0), blocks(0), iColt(0);
    dim3 threadsPerBlock, blocksPerGrid;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    std::cout <<  " d_Ucar: " << *d_Ucar << std::endl;
    std::cout <<  " d_tempi: " << *d_tempr << std::endl;
    std::cout <<  " d_tempr: " << *d_tempi << std::endl;
    std::cout <<  " ipb: " << ipb[*nLevels] << std::endl;
    std::cout <<  " ipe: " << ipe[*nLevels] << std::endl;
    std::cout <<  " plp: " << plp[*nLevels] << std::endl;
    std::cout <<  " plt: " << plt[*nLevels] << std::endl;
    std::cout <<  " iColt: " << iColt_in[0] - 1 << std::endl;
    std::cout <<  " nLevels: " << *nLevels << std::endl;

    iColt = iColt_in[0] - 1;
    patches = ipe[*nLevels] - ipb[*nLevels] + 1;
    //patches = ((*ipe) - (*ipb) + 1) / 4;
    threadsPerBlock.x = TILE_SIZE_X;
    threadsPerBlock.y = TILE_SIZE_Y;
    blocksPerGrid.x = (plt[*nLevels] + TILE_SIZE_Y - 1) / TILE_SIZE_Y;

    blocks = ((plp[*nLevels] * patches) + TILE_SIZE_Y - 1);
    blocksPerGrid.y = min(((int) blocks / TILE_SIZE_Y), MAX_GRID_DIM_LEN);
    blocksPerGrid.z = ((blocks / TILE_SIZE_Y) + MAX_GRID_DIM_LEN - 1) / MAX_GRID_DIM_LEN;

    std::cout << "launching phase0 seg4 with " << patches << " patches, " << plp[*nLevels] << " phi-indices, " <<
        plt[*nLevels] << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << " X " << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y << " X " << blocksPerGrid.z << " blocks" << std::endl;
    prep_seg_4_kernel<<<blocksPerGrid, threadsPerBlock>>> ( 
         (cmplx3 *) *d_Ucar, 
         (real3 *) *d_tempr, 
         (real3 *) *d_tempi, 
         patches,
         plp[*nLevels], plt[*nLevels],
         iColt);
    
    /*
    */
    long long devRc = cudaGetLastError();
    //if(devRc) {
    printf("seg 4 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    //}
    cudaDeviceSynchronize();
}

void iterative_0_phase_seg_3_(
                 real **d_I_grid_rhat_ip1,
                 long long *ipb, long long *ipe,
                 long long *plp, long long *plt,
                 //long long *iColt_in,
                 long long *level,
                 real *ang_phi,
                 real *ang_theta,
                 real *phi_offset,
                 long long *nPoints)
{
    long long elements(0), blocks(0);
    dim3 threadsPerBlock, blocksPerGrid;
    real dPhi(0), dTheta(0);

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    std::cout <<  " d_I_grid_rhat_ip1: " << *d_I_grid_rhat_ip1 << std::endl;
    std::cout <<  " ipb: " << ipb[0] << std::endl;
    std::cout <<  " ipe: " << ipe[0] << std::endl;
    std::cout <<  " plp: " << plp[0] << std::endl;
    std::cout <<  " plt: " << plt[0] << std::endl;
    std::cout <<  " level: " << *level << std::endl;
    std::cout <<  " ang_phi: " << *ang_phi << std::endl;
    std::cout <<  " ang_theta: " << *ang_theta << std::endl;
    std::cout <<  " phi_offset: " << *phi_offset << std::endl;
    std::cout <<  " nPoints: " << *nPoints << std::endl;
        
    dPhi = *ang_phi / (plp[*level] - 1 - (2 * (*nPoints)));
    dTheta = *ang_theta / (plt[*level] - 1 - (2 * (*nPoints))); 
    elements = (plp[*level]) * (plt[*level]);
    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching phase0 seg2 with " << plp[*level] << " phi-indices, " << 
        plt[*level] << " theta indices " << std::endl;
        std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;
        std::cout << "dPhi: " << dPhi << ", dTheta: " << dTheta << std::endl;
     
    prep_seg_2_kernel<<<blocksPerGrid, threadsPerBlock>>> ( 
        (real3 *) *d_I_grid_rhat_ip1, 
        plp[*level], plt[*level],
        plp[0], plt[0],
        *level,
        dPhi, 
        dTheta,
        *phi_offset,
        *nPoints);
        /* 
        */

    printf("seg 2 kernel launch returned %s\n", cudaGetErrorString(cudaGetLastError()));
    
    cudaDeviceSynchronize();
}

void phase_removal_(real **d_tempr,
                 real **d_tempi,
                 real **d_cent_patch_ccar1,
                 real **d_I_grid_rhat_ip1,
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

    patches = ((*ipe) - (*ipb)) + 1;

    elements = patches * (*plp) * (*plt);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching phase_removal seg1 with " << patches << " patches, " << *plp << " phi-indices, " << 
    *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    std::cout <<  " d_tempr: " << *d_tempr << std::endl;
    std::cout <<  " d_tempi: " << *d_tempi << std::endl;
    std::cout <<  " d_cent_patch_ccar1: " << *d_cent_patch_ccar1 << std::endl;
    std::cout <<  " d_I_grid_rhat_ip1: " << *d_I_grid_rhat_ip1 << std::endl;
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

    phase_removal_seg_1_kernel<<<blocksPerGrid, threadsPerBlock>>> ((real3 *) *d_tempr, 
         (real3 *) *d_tempi, 
         (real3 *) *d_cent_patch_ccar1, 
         (real3 *) *d_I_grid_rhat_ip1, 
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

    cudaDeviceSynchronize();    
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

real testData = -1.0;

void iterative_4_phase_host_rt_(real **d_temp, real **d_e_f_l_out, real **d_e_f_l, real *cc, long long *p, long long *p1, long long *ipb, long long *ipe, long long *plpl, long long *pltl, 
                       long long *plplm1, long long *pltlm1, long long *tile_size, long long *threads_factor)
{
    int patches(0), elements(0);
    dim3 threadsPerBlock, blocksPerGrid;
    ExtraPointsData extraPoints;
    CCData CC;

    testData *= -1;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif

    std::cout << 
    "d_temp: " << *d_temp << std::endl << 
    "d_e_f_l_out: " << *d_e_f_l_out  << std::endl << 
    "d_e_f_l: " << *d_e_f_l << std::endl << 
    "cc: " << cc << std::endl << 
    "p: " << *p << std::endl << 
    "p1: " << *p1 << std::endl << 
    "ipb: " << *ipb << std::endl << 
    "ipe: " <<  *ipe << std::endl << 
    "plpl: " << *plpl << std::endl << 
    "pltl: " <<  *pltl << std::endl << 
    "plplm1: " <<  *plplm1 << std::endl << 
    "pltlm1: " <<  *pltlm1 << std::endl << 
    "tile_size: " << *tile_size << std::endl << 
    "thread_factor: " << *threads_factor << std::endl; 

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
        std::cout << "ilegal value " << *threads_factor << "  of threads_factor. abort!" << std::endl;
        return;
    }

    if( (*tile_size != 8) && (*tile_size != 16) ) {
        std::cout << "ilegal value " << *tile_size << " of tile_size. abort!" << std::endl;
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
        ((real3 *) *d_temp, (real3 *) *d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC, testData);

    cudaError_t devRc = cudaGetLastError();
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
        ((real3 *) *d_e_f_l, (real3 *) *d_e_f_l, patches, *plpl, *pltl, *plplm1, *pltlm1, extraPoints, 4, 1, CC, testData);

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
    
    //int totalThreads = blocksPerGrid.y * blocksPerGrid.x;// * threadsPerBlock.x * threadsPerBlock.y;
    int packFactor = max(TILE_SIZE / patches, 1);
    
    blocksPerGrid.y = (blocksPerGrid.y + packFactor - 1) / packFactor;

    blocksPerGrid.x *= (blocksPerGrid.y / (MAX_GRID_DIM_LEN - 1)) + 1;
    blocksPerGrid.y = min((MAX_GRID_DIM_LEN - 1), blocksPerGrid.y);


    std::cout << "launching phase4 seg3 with " << patches << " patches, " << *plplm1 << " phi-indices, " << 
    *pltlm1 <<" theta indices" << std::endl <<
    "total of " << elements << " elements in " << elements * 3 * sizeof(real) << " bytes" << std::endl << 
    "block size: (" << threadsPerBlock.x << ", " << threadsPerBlock.y << ") threads" << std::endl <<
    "grid size: (" << blocksPerGrid.x << ", " << blocksPerGrid.y << ") blocks" << std::endl <<
    "packFactor: " << packFactor << std::endl;
    /*
    */
    interp_4_phase_seg_3_kernel<<<blocksPerGrid, threadsPerBlock>>> 
        ((real3 *) *d_e_f_l_out, (real3 *) *d_e_f_l, patches, *plplm1, *pltlm1, packFactor, testData);
    //real *pTemp = *d_e_f_l_out;
    //*d_e_f_l_out = *d_e_f_l;  
    //*d_e_f_l = pTemp;

    devRc = cudaGetLastError();
    if(devRc) {
    printf("seg 3 kernel launch returned %s\n", cudaGetErrorString(devRc));
    }

    printf("kernel launch returned %s\n", cudaGetErrorString(devRc));
    cudaDeviceSynchronize();    
}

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

    cudaError_t devRc = cudaGetLastError();
    //if(devRc) {
    printf("seg 1 kernel launch returned %s\n", cudaGetErrorString(devRc));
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
    printf("seg 2 kernel launch returned %s\n", cudaGetErrorString(devRc));
    //}
    
  /**/
    cudaDeviceSynchronize();    

#endif    
}






void interp_finalize_(real **d_tempr,
                 real **d_tempi,
                 real **d_Ucar,
                 long long *ipb, long long *ipe,
                 long long *plp, long long *plt)
{
    long long patches(0), blocks(0);
    cudaError_t devRc;
    dim3 threadsPerBlock, blocksPerGrid;

#ifdef SINGLE_PRECISION_INTERP
    std::cout << "-------- ATTENTION! RUNNING IN SINGLE PRECISION MODE! --------" << std::endl;
#endif
    //long long packFactor(TILE_SIZE_Y / patches);
    //long long packed((packFactor * patches) / TILE_SIZE_Y);
    patches = *ipe - *ipb + 1;    

    threadsPerBlock.x = TILE_SIZE_X;
    threadsPerBlock.y = TILE_SIZE_Y;
    blocksPerGrid.y = (*plt + TILE_SIZE_Y - 1) / TILE_SIZE_Y;

    blocks = ((*plp * patches) + TILE_SIZE_Y - 1);
    blocksPerGrid.x = min(((int) blocks / TILE_SIZE_X), MIN_GRID_DIM_LEN);
    blocksPerGrid.z = ((blocks / TILE_SIZE_X) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN;

    std::cout << "launching phase6 with " << patches << " patches, " << *plp << " phi-indices, " <<
        *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << " X " << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y << " X " << blocksPerGrid.z << " blocks" << std::endl;

    std::cout <<  " d_tempr: " << *d_tempr << std::endl;
    std::cout <<  " d_tempi: " << *d_tempi << std::endl;
    std::cout <<  " d_Ucar: " << *d_Ucar << std::endl;
    std::cout <<  " totalPatches: " << patches << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    /*
    */
    interp_finalize_kernel<<<blocksPerGrid, threadsPerBlock>>> ((real3 *) *d_tempr,
         (real3 *) *d_tempi,
         (cmplx3 *) *d_Ucar,
         patches,
         *plp, *plt);
    devRc = cudaGetLastError();
    printf("phase 6 kernel launch returned %s\n", cudaGetErrorString(devRc));
    
    cudaDeviceSynchronize();    
}






void grid_obs_gpu_(vect3 **d_grid_rhat, 
               long long *plt, long long *plp,
               real *d_th, real *d_phi,
           long long *np, long long *phi_offset)
{
    long long elements(0), blocks(0);
    dim3 threadsPerBlock, blocksPerGrid;

    elements = (*plp) * (*plt);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching grid_obs_kernel with " << *plp << " phi-indices, " <<
        *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    std::cout <<  " d_grid_rhat: " << *d_grid_rhat << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) << " d_th: " << *d_th << std::endl;
    std::cout << std::setprecision(std::numeric_limits<double>::digits10 + 1) <<" d_phi: " << *d_phi << std::endl;
    std::cout <<  " phi_offset: " << *phi_offset << std::endl;
    std::cout <<  " np: " << *np << std::endl;

    grid_obs_kernel<<<blocksPerGrid, threadsPerBlock>>> (*d_grid_rhat, *plp, *plt, *d_th, *d_phi, *np, *phi_offset);

    cudaError_t devRc = cudaGetLastError();
    //if(devRc) {
        printf("grid_obs kernel launch returned %s\n", cudaGetErrorString(devRc));
    //}

  /**/
    cudaDeviceSynchronize();
}

void translate_origin_gpu_(vect3 **d_grid_rhat,
               real3 **d_field, vect3 *transl_vec,
               long long *plt, long long *plp, real *k0)
{
    long long elements(0), blocks(0);
    dim3 threadsPerBlock, blocksPerGrid;
    vect3 &transl(*transl_vec);

    elements = (*plp) * (*plt);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching translate_origin_kernel with " << *plp << " phi-indices, " <<
        *plt << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    std::cout <<  " d_grid_rhat: " << *d_grid_rhat << std::endl;
    std::cout <<  " d_field: " << *d_field << std::endl;
    std::cout <<  " transl_vect: " << "(" << transl.x << ", " << transl.y << ", " << transl.z << ")" << std::endl;
    std::cout <<  " plp: " << *plp << std::endl;
    std::cout <<  " plt: " << *plt << std::endl;
    std::cout <<  " k0: " << *k0 << std::endl;

    translate_origin_kernel<<<blocksPerGrid, threadsPerBlock>>> (*d_grid_rhat, (cmplx3 *) *d_field, *transl_vec, *plt, *plp, *k0);

    cudaError_t devRc = cudaGetLastError();
    //if(devRc) {
        printf("translate_origin kernel launch returned %s\n", cudaGetErrorString(devRc));
    //}

  /**/
    cudaDeviceSynchronize();
}

void single_interp_gpu_(real **d_field_coarse, 
                        long long *plp_coarse, long long *plt_coarse, 
                        long long *subdiv_phi, long long *subdiv_theta,  
                        long long *plp_fine, long long *plt_fine, 
                        real **d_cc_phi, real **d_cc_theta, 
                        long long *p, long long *p1,
                        real **d_field_mid, real **d_field_fine)
{
    long long elements(0), blocks(0);
    dim3 threadsPerBlock, blocksPerGrid;

    elements = (*plp_coarse) * (*plt_fine);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching single_iterpn_01_kernel with " << *plp_coarse << " phi-indices, " <<
        *plt_fine << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    std::cout <<  " d_field_coarse: " << *d_field_coarse << std::endl;
    std::cout <<  " d_field_mid: " << *d_field_mid << std::endl;
    std::cout <<  " d_cc_theta: " << *d_cc_theta << std::endl;
    std::cout <<  " subdiv_phi: " << *subdiv_phi << std::endl;
    std::cout <<  " subdiv_thata: " << *subdiv_theta << std::endl;
    std::cout <<  " p: " << *p << std::endl;
    std::cout <<  " p1: " << *p1 << std::endl;

    int *interp_theta_lut(0);
    cudaMallocHost(&interp_theta_lut, *plt_fine * 3 * sizeof(int));
    int *d_interp_theta_lut(0); 
    cudaMalloc(&d_interp_theta_lut, *plt_fine * 3 * sizeof(int));
    std::cout <<  " d_interp_theta_lut: " << d_interp_theta_lut << std::endl;

    interp_theta_lut[0 * 3 + 0] = *subdiv_theta - 2;
    interp_theta_lut[0 * 3 + 1] = 1;
    interp_theta_lut[1 * 3 + 0] = *subdiv_theta - 1;
    interp_theta_lut[1 * 3 + 1] = 1;

    int i(0);
    for(i = 0; i < (*subdiv_theta * (*plt_coarse - (2**p + *p1))); i++) {
        interp_theta_lut[(i + 2) * 3 + 0]  = i  % *subdiv_theta;
        interp_theta_lut[(i + 2) * 3 + 1]  = (i  % *subdiv_theta) == 0 ? 0 : 1;
    }

    interp_theta_lut[(i + 2) * 3 + 0] = 0;
    interp_theta_lut[(i + 2) * 3 + 1] = 0;
    i++;
    interp_theta_lut[(i + 2) * 3 + 0] = 1;
    interp_theta_lut[(i + 2) * 3 + 1] = 1;
    i++;
    interp_theta_lut[(i + 2) * 3 + 0] = 2;
    interp_theta_lut[(i + 2) * 3 + 1] = 1;

    std::ofstream f;
    f.open("lut.txt");
    for(i = 0; i <= ((*plt_coarse - 5) * *subdiv_theta + 5); i++) {
        interp_theta_lut[i * 3 + 2] = *p + *p1 + (((i + 1) - *p - (interp_theta_lut[i * 3 + 0] + 1)) / *subdiv_theta) - 1;
        f << i + 1 << ":"    <<  interp_theta_lut[i * 3 + 0] + 1 << "    ," << interp_theta_lut[i * 3 + 1] << "    ," << interp_theta_lut[i * 3 + 2] + 1 << std::endl; 
        //std::cout << i << std::endl;
    }
    f.close();

    cudaMemcpy(d_interp_theta_lut, interp_theta_lut, *plt_fine * 3 * sizeof(int), cudaMemcpyHostToDevice);
    cudaError_t devRc = cudaGetLastError();
    printf("cudaMemcpy() returned %s\n", cudaGetErrorString(devRc));

    single_interp_01_kernel<<<blocksPerGrid, threadsPerBlock>>> ((cmplx3 *) *d_field_coarse, 
                                                                (cmplx3 *) *d_field_mid, 
                                                                *d_cc_theta, d_interp_theta_lut, 
                                                                *plp_coarse, *plt_fine, *subdiv_theta, *p, *p1);

    devRc = cudaGetLastError();
    printf("single_interp_01 kernel launch returned %s\n", cudaGetErrorString(devRc));

    cudaDeviceSynchronize();

    elements = (*plp_fine) * (*plt_fine);

    threadsPerBlock = 256;

    blocks = elements + (threadsPerBlock.x - 1);
    blocksPerGrid.x = min((int) blocks / threadsPerBlock.x, MIN_GRID_DIM_LEN);
    blocksPerGrid.y = (((blocks / threadsPerBlock.x) + MIN_GRID_DIM_LEN - 1) / MIN_GRID_DIM_LEN);

    std::cout << "launching single_iterpn_02_kernel with " << *plp_fine << " phi-indices, " <<
        *plt_fine << " theta indices " << std::endl;
    std::cout << "block size: " << threadsPerBlock.x << ", " << blocksPerGrid.x << " X " << blocksPerGrid.y<< " blocks" << std::endl;

    single_interp_02_kernel<<<blocksPerGrid, threadsPerBlock>>> ((cmplx3 *) *d_field_mid, 
                                                                (cmplx3 *) *d_field_fine, 
                                                                *d_cc_phi, d_interp_theta_lut, 
                                                                *plp_coarse, *plp_fine, *plt_fine, *subdiv_phi, *p, *p1);

    devRc = cudaGetLastError();
    printf("single_interp_02 kernel launch returned %s\n", cudaGetErrorString(devRc));

    devRc = cudaFree(d_interp_theta_lut);
    printf("cudaFree returned %s\n", cudaGetErrorString(devRc));
}

void edge_integration_gpu_(long long *patches_fine, long long *plp, 
                           long long *plt, long long *ipb, long long *ipe, long long *n_e, 
                           real *rhomax, real **d_rmax, point **d_point_edge, 
                           real **d_M12_obs_local, real **d_M12_local_obs, 
                           vect3_local **d_repere_local, real **d_sin_theta0e, 
                           real **d_cos_theat0e, real **d_sin_theta0e_sq,
                           real **d_inv_sin_theta0e, real **d_cot_theta0e, 
                           real **d_cos_phi0e, real **d_sin_phi0esur2,
                           real **d_abs_cos_phi0esur2, real **d_sign_pimphi0e, 
                           real **d_H_zi, real **d_E_zi)
{

}


}


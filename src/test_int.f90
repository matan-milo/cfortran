program testLib

use UnitTestUtilsDecl
use mvect3
use constantes
IMPLICIT NONE

real*8, dimension(:,:,:,:), allocatable :: NxN
real*8, dimension(:,:,:,:), allocatable :: dst
integer :: flatSize, i, k, elementSize

real*8,dimension(:,:,:), allocatable  :: C_grid_rhat1
real*8,dimension(:,:,:),allocatable :: real_integrand_prep_J_ip  !,integrand_prep_M
real*8,dimension(:,:,:),allocatable :: imag_integrand_prep_J_ip  !,integrand_prep_M
real*8,dimension(:,:,:,:), allocatable :: M12_surf_sph_obs
real*8,dimension(:,:,:,:), allocatable :: M12_sph_obs_obs
real*8,dimension(:,:,:,:), allocatable :: Uc
real*8,dimension(:,:,:,:), allocatable :: Uc_ref
real*8,dimension(:,:,:), allocatable :: rprime_iwi1
real*8,dimension(:), allocatable :: wi
real*8,dimension(:), allocatable :: k0
integer, dimension(:), allocatable :: ipb
integer, dimension(:), allocatable :: ipe
integer, dimension(:), allocatable :: plp
integer, dimension(:), allocatable :: plt
integer, dimension(:), allocatable :: n_wi

integer*8 :: d_C_grid_rhat1, d_rprime_iwi1, d_real_integrand_prep_J_ip, d_imag_integrand_prep_J_ip, d_M12_surf_sph_obs, d_M12_sph_obs_obs, d_wi, d_Uc
integer, allocatable :: dims(:)
character(len=128) :: path

integer :: rc, diff_count, first_diff
integer :: GetDeviceArray
integer :: SetDeviceArray
!integer*8 :: AddDeviceArray
integer :: CmpArray
!integer :: GetDiffCount
!integer :: GetFirstDiff
real*8 :: tol

!call SetTextMode(1)

type (vect3), dimension(100,100,100) :: I_grid_rhat

I_grid_rhat = vect3(0, 1, 0)

path = '../mlpo_gpu/data/C_grid_rhat15.arr'//char(0)
call QueryArray(elementSize, dims, path)
ALLOCATE(C_grid_rhat1(dims(1), dims(2), dims(3)))
call LoadArray(C_grid_rhat1, dims, size(dims), path)

d_C_grid_rhat1 = 0
d_C_grid_rhat1 = AddDeviceArray(shape(C_grid_rhat1), size(shape(C_grid_rhat1)))
print *, 'received device array pointer: ', d_C_grid_rhat1

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(C_grid_rhat1)
rc = SetDeviceArray(C_grid_rhat1, shape(C_grid_rhat1), size(shape(C_grid_rhat1)), d_C_grid_rhat1)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/rprime_iwi15.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(rprime_iwi1(dims(1), dims(2), dims(3)))
call LoadArray(rprime_iwi1, dims, size(dims), path)

d_rprime_iwi1 = 0
d_rprime_iwi1 = AddDeviceArray(shape(rprime_iwi1), size(shape(rprime_iwi1)))
print *, 'received device array pointer: ', d_rprime_iwi1

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(rprime_iwi1)
rc = SetDeviceArray(rprime_iwi1, shape(rprime_iwi1), size(shape(rprime_iwi1)), d_rprime_iwi1)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/real_integrand_prep_J_ip5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(real_integrand_prep_J_ip(dims(1), dims(2), dims(3)))
call LoadArray(real_integrand_prep_J_ip, dims, size(dims), path)

d_real_integrand_prep_J_ip= 0
d_real_integrand_prep_J_ip = AddDeviceArray(shape(real_integrand_prep_J_ip), size(shape(real_integrand_prep_J_ip)))
print *, 'received device array pointer: ', d_real_integrand_prep_J_ip

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(real_integrand_prep_J_ip)
rc = SetDeviceArray(real_integrand_prep_J_ip, shape(real_integrand_prep_J_ip), size(shape(real_integrand_prep_J_ip)), d_real_integrand_prep_J_ip)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/imag_integrand_prep_J_ip5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(imag_integrand_prep_J_ip(dims(1), dims(2), dims(3)))
call LoadArray(imag_integrand_prep_J_ip, dims, size(dims), path)

d_imag_integrand_prep_J_ip = 0
d_imag_integrand_prep_J_ip = AddDeviceArray(shape(imag_integrand_prep_J_ip), size(shape(imag_integrand_prep_J_ip)))
print *, 'received device array pointer: ', d_imag_integrand_prep_J_ip

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(imag_integrand_prep_J_ip)
rc = SetDeviceArray(imag_integrand_prep_J_ip, shape(imag_integrand_prep_J_ip), size(shape(imag_integrand_prep_J_ip)), d_imag_integrand_prep_J_ip)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/M12_surf_sph_obs5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(M12_surf_sph_obs(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(M12_surf_sph_obs, dims, size(dims), path)

d_M12_surf_sph_obs = 0
d_M12_surf_sph_obs = AddDeviceArray(shape(M12_surf_sph_obs), size(shape(M12_surf_sph_obs)))
print *, 'received device array pointer: ', d_M12_surf_sph_obs

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(M12_surf_sph_obs)
rc = SetDeviceArray(M12_surf_sph_obs, shape(M12_surf_sph_obs), size(shape(M12_surf_sph_obs)), d_M12_surf_sph_obs)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/M12_sph_obs_obs5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(M12_sph_obs_obs(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(M12_sph_obs_obs, dims, size(dims), path)

d_M12_sph_obs_obs = 0
d_M12_sph_obs_obs = AddDeviceArray(shape(M12_sph_obs_obs), size(shape(M12_sph_obs_obs)))
print *, 'received device array pointer: ', d_M12_sph_obs_obs

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(M12_sph_obs_obs)
rc = SetDeviceArray(M12_sph_obs_obs, shape(M12_sph_obs_obs), size(shape(M12_sph_obs_obs)), d_M12_sph_obs_obs)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/wi5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(wi(dims(1)))
call LoadArray(wi, dims, size(dims), path)

d_wi = 0
d_wi = AddDeviceArray(shape(wi), size(shape(wi)))
print *, 'received device array pointer: ', d_wi

print *, 'SetDeviceArray() called for C_grid_rhat1: ', loc(wi)
rc = SetDeviceArray(wi, shape(wi), size(shape(wi)), d_wi)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/Uc5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(Uc(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(Uc), ', ', product(shape(Uc))*8, 'bytes'

d_Uc = 0
d_Uc = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_Uc





path = '../mlpo_gpu/data/ipb5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(ipb(dims(1)))
call LoadArrayInt(ipb, dims, size(dims), path)

path = '../mlpo_gpu/data/ipe5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(ipe(dims(1)))
call LoadArrayInt(ipe, dims, size(dims), path)

path = '../mlpo_gpu/data/plp5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plp(dims(1)))
call LoadArrayInt(plp, dims, size(dims), path)

path = '../mlpo_gpu/data/plt5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plt(dims(1)))
call LoadArrayInt(plt, dims, size(dims), path)

path = '../mlpo_gpu/data/n_wi5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(n_wi(dims(1)))
call LoadArrayInt(n_wi, dims, size(dims), path)

path = '../mlpo_gpu/data/k05.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(k0(dims(1)))
call LoadArray(k0, dims, size(dims), path)

write (*, 1010) d_C_grid_rhat1 
write (*, 1010) d_Uc
write (*, 1010) d_real_integrand_prep_J_ip
write (*, 1010) d_imag_integrand_prep_J_ip
write (*, 1010) d_rprime_iwi1 
write (*, 1010) d_M12_surf_sph_obs
write (*, 1010) d_M12_sph_obs_obs
write (*, 1010) d_wi
print *, ipb(size(ipb))
print *, ipe(size(ipe))
print *, plp(size(plp))
print *, plt(size(plt))
print *, n_wi(1)

1010 FORMAT (Z16)

call fnlvl_integration(d_C_grid_rhat1, d_Uc, d_real_integrand_prep_J_ip, d_imag_integrand_prep_J_ip, d_rprime_iwi1, d_M12_surf_sph_obs, d_M12_sph_obs_obs, d_wi, ipb(size(ipb)), ipe(size(ipe)), plp(size(plp)), plt(size(plt)), n_wi(1), k0(1))

path = './data/Uc_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(Uc)
rc = GetDeviceArray(Uc, shape(Uc), size(shape(Uc)), d_Uc)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(Uc, shape(Uc), size(shape(Uc)), path)

path = '../mlpo_gpu/data/Uc5.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(Uc_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(Uc_ref), ', ', product(shape(Uc))*8, 'bytes'
call LoadArray(Uc_ref, dims, size(dims), path)

tol = 0.000001
call SetTolerance(tol)
rc = CmpArray(Uc_ref, Uc, shape(Uc_ref), shape(Uc), size(shape(Uc_ref)), size(shape(Uc)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

end


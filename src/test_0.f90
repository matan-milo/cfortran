program testLib

use UnitTestUtilsDecl

IMPLICIT NONE

integer :: flatSize, i, k, elementSize

complex*16, dimension(:,:,:), allocatable :: Ucar
real*8,dimension(:,:,:), allocatable :: cen_pat_ccar_ip1
real*8,dimension(:,:,:,:,:), allocatable  :: I_grid_rhat1
real*8,dimension(:,:,:), allocatable :: cen_pat_ccar_ip1_gpu
real*8,dimension(:,:,:,:,:), allocatable  :: I_grid_rhat1_gpu
real*8,dimension(:,:,:,:), allocatable  :: tempr
real*8,dimension(:,:,:,:), allocatable  :: tempi
real*8,dimension(:,:,:,:), allocatable  :: tempr_gpu
real*8,dimension(:,:,:,:), allocatable  :: tempi_gpu
real*8,dimension(:), allocatable  :: ang_phi
real*8,dimension(:), allocatable  :: ang_theta
real*8,dimension(:), allocatable  :: Phi_offset
type(vect3),dimension(:), allocatable :: cen_pat_ccar_ip
type(vect3),dimension(:,:), allocatable  :: C_grid_rhat
integer, dimension(:), allocatable :: ipb
integer, dimension(:), allocatable :: ipe
integer, dimension(:), allocatable :: plp
integer, dimension(:), allocatable :: plt
integer, dimension(:), allocatable :: nLevels
integer, dimension(:), allocatable :: iColt
integer, dimension(:), allocatable :: dims_i_grid_rhat1
integer, dimension(:), allocatable :: dims_cen_pat_ccar_ip1
!integer, dimension(:), allocatable :: dims_tempr
!integer, dimension(:), allocatable :: dims_tempi
integer, dimension(:), allocatable :: NP

integer*8 :: d_Ucar, d_I_grid_rhat1, d_cen_pat_ccar_ip1, d_C_grid_rhat, d_cen_pat_ccar_ip, d_tempr, d_tempi
integer, allocatable :: dims(:)
character(len=128) :: path

integer :: rc, diff_count, first_diff
integer :: currL, textMode
integer :: GetDeviceArray
integer :: SetDeviceArray
integer :: GetDeviceArrayVect3
integer :: SetDeviceArrayVect3
integer :: GetDeviceArrayComplex
integer :: SetDeviceArrayComplex
!integer*8 :: AddDeviceArray
integer :: CmpArray
!integer :: GetDiffCount
!integer :: GetFirstDiff
real*8 :: tol
character(len=128) :: cmdVal 
logical bool

currL = 5

call read_cmd_line()

if( is_cmd_arg_present("--text_inputs") ) then
    textMode = 1
else
    textMode = 0
end if

call SetTextMode(textMode)

!rc = get_cmd_arg_val("--level", cmdVal)
!read(cmdVal,*) currL
!print *, 'requested level is:', currL

path = '../mlpo_gpu/data/Ucar.arr'//char(0)
!DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(Ucar(dims(1), dims(2), dims(3)))
call LoadArrayComplex(Ucar, dims, size(dims), path)

d_Ucar = 0
print *, 'calling AddDeviceArrayComplex for Ucar: ', loc(Ucar)
d_Ucar = AddDeviceArrayComplex(shape(Ucar), size(shape(Ucar)))
print *, 'received device array pointer: ', d_Ucar

print *, 'SetDeviceArray() called for Ucar: ', loc(Ucar)
rc = SetDeviceArrayComplex(Ucar, shape(Ucar), size(shape(Ucar)), d_Ucar)
print *, 'SetDeviceArray() returned: ', rc

path = '../mlpo_gpu/data/cen_pat_ccar_ip.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(cen_pat_ccar_ip(dims(1)))
call LoadArrayVect3(cen_pat_ccar_ip, dims, size(dims), path)

d_cen_pat_ccar_ip = 0
d_cen_pat_ccar_ip = AddDeviceArrayVect3(shape(cen_pat_ccar_ip), size(shape(cen_pat_ccar_ip)))
print *, 'received device array pointer: ', d_cen_pat_ccar_ip

print *, 'SetDeviceArray() called for cen_pat_ccar_ip: ', loc(cen_pat_ccar_ip)
rc = SetDeviceArrayVect3(cen_pat_ccar_ip, shape(cen_pat_ccar_ip), size(shape(cen_pat_ccar_ip)), d_cen_pat_ccar_ip)
print *, 'SetDeviceArray() returned: ', rc


path = '../mlpo_gpu/data/C_grid_rhat.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(C_grid_rhat(dims(1), dims(2)))
call LoadArrayVect3(C_grid_rhat, dims, size(dims), path)

d_C_grid_rhat = 0
d_C_grid_rhat = AddDeviceArrayVect3(shape(C_grid_rhat), size(shape(C_grid_rhat)))
print *, 'received device array pointer: ', d_C_grid_rhat

print *, 'SetDeviceArray() called for C_grid_rhat: ', loc(C_grid_rhat)
rc = SetDeviceArrayVect3(C_grid_rhat, shape(C_grid_rhat), size(shape(C_grid_rhat)), d_C_grid_rhat)
print *, 'SetDeviceArray() returned: ', rc

path = '../mlpo_gpu/data/Ang_phi.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(Ang_phi(dims(1)))
call LoadArray(Ang_phi, dims, size(dims), path)

path = '../mlpo_gpu/data/Ang_theta.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(Ang_theta(dims(1)))
call LoadArray(Ang_theta, dims, size(dims), path)

path = '../mlpo_gpu/data/Phi_offset.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(Phi_offset(dims(1)))
call LoadArray(Phi_offset, dims, size(dims), path)

Path = '../mlpo_gpu/data/ipb.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(ipb(dims(1)))
call LoadArrayInt(ipb, dims, size(dims), path)

path = '../mlpo_gpu/data/ipe.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(ipe(dims(1)))
call LoadArrayInt(ipe, dims, size(dims), path)

path = '../mlpo_gpu/data/plp.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plp(dims(1)))
call LoadArrayInt(plp, dims, size(dims), path)

path = '../mlpo_gpu/data/plt.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plt(dims(1)))
call LoadArrayInt(plt, dims, size(dims), path)

path = '../mlpo_gpu/data/icol.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(iColt(dims(1)))
call LoadArrayInt(iColt, dims, size(dims), path)

path = '../mlpo_gpu/data/NL.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(nLevels(dims(1)))
call LoadArrayInt(nLevels, dims, size(dims), path)

path = '../mlpo_gpu/data/NP.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(NP(dims(1)))
call LoadArrayInt(NP, dims, size(dims), path)

path = '../mlpo_gpu/data/dims_I_grid_rhat1.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(dims_I_grid_rhat1(dims(1)))
call LoadArrayInt(dims_I_grid_rhat1, dims, size(dims), path)

d_I_grid_rhat1 = 0

d_I_grid_rhat1 = AddDeviceArray(dims_I_grid_rhat1, size(dims_I_grid_rhat1))
print *, 'received device array pointer: ', d_I_grid_rhat1

path = '../mlpo_gpu/data/dims_cen_pat_ccar_ip1.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(dims_cen_pat_ccar_ip1(dims(1)))
call LoadArrayInt(dims_cen_pat_ccar_ip1, dims, size(dims), path)

d_cen_pat_ccar_ip1 = 0
d_cen_pat_ccar_ip1 = AddDeviceArray(dims_cen_pat_ccar_ip1, size(dims_cen_pat_ccar_ip1))
print *, 'received device array pointer: ', d_cen_pat_ccar_ip1

path = '../mlpo_gpu/data/tempr.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)

d_tempr = 0
d_tempr = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_tempr

path = '../mlpo_gpu/data/tempi.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)

d_tempi = 0
d_tempi = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_tempi


if( is_cmd_arg_present("--text_outputs") ) then
    textMode = 1
else
    textMode = 0
end if

call SetTextMode(textMode)

write (*, 1010) d_cen_pat_ccar_ip
write (*, 1010) d_C_grid_rhat 
write (*, 1010) d_cen_pat_ccar_ip1
write (*, 1010) d_I_grid_rhat1 
print *, ipb
print *, ipe
print *, plp
print *, plt
print *, iColt(1)
print *, nLevels(1)
print *, dims_cen_pat_ccar_ip1
print *, dims_I_grid_rhat1
print *, Ang_phi(1)
print *, Ang_theta(1)
print *, Phi_offset(1)
print *, NP(1)

1010 FORMAT (Z16)

call iterative_0_phase_seg_1(d_cen_pat_ccar_ip, d_C_grid_rhat, d_cen_pat_ccar_ip1, d_I_grid_rhat1, ipb, ipe, plp, plt, iColt(1), nLevels(1), Ang_phi(1), Ang_theta(1), Phi_offset(1), NP(1))
call iterative_0_phase_seg_2(d_Ucar, d_tempr, d_tempi, plp, plt, ipb, ipe, iColt(1), nLevels(1))


path = './data/I_grid_rhat1_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(I_grid_rhat1_gpu)
ALLOCATE(I_grid_rhat1_gpu(dims_I_grid_rhat1(1), dims_I_grid_rhat1(2), dims_I_grid_rhat1(3), dims_I_grid_rhat1(4), dims_I_grid_rhat1(5)))
rc = GetDeviceArray(I_grid_rhat1_gpu, dims_I_grid_rhat1, size(dims_I_grid_rhat1), d_I_grid_rhat1)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(I_grid_rhat1_gpu, shape(I_grid_rhat1_gpu), size(shape(I_grid_rhat1_gpu)), path)

path = './data/cen_pat_ccar_ip1_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(cen_pat_ccar_ip1_gpu)
ALLOCATE(cen_pat_ccar_ip1_gpu(dims_cen_pat_ccar_ip1(1), dims_cen_pat_ccar_ip1(2), dims_cen_pat_ccar_ip1(3)))
rc = GetDeviceArray(cen_pat_ccar_ip1_gpu, shape(cen_pat_ccar_ip1_gpu), size(shape(cen_pat_ccar_ip1_gpu)), d_cen_pat_ccar_ip1)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(cen_pat_ccar_ip1_gpu, shape(cen_pat_ccar_ip1_gpu), size(shape(cen_pat_ccar_ip1_gpu)), path)

path = '../mlpo_gpu/data/I_grid_rhat1.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(I_grid_rhat1(dims(1), dims(2), dims(3), dims(4), dims(5)))
print *, 'received host array pointer: ', loc(I_grid_rhat1), ', ', product(shape(I_grid_rhat1))*elementSize, 'bytes'
call LoadArray(I_grid_rhat1, dims, size(dims), path)

path = '../mlpo_gpu/data/cen_pat_ccar_ip1.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(cen_pat_ccar_ip1(dims(1), dims(2), dims(3)))
print *, 'received host array pointer: ', loc(cen_pat_ccar_ip1), ', ', product(shape(cen_pat_ccar_ip1))*elementSize, 'bytes'
call LoadArray(cen_pat_ccar_ip1, dims, size(dims), path)

path = '../mlpo_gpu/data/tempr.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr), ', ', product(shape(tempr))*elementSize, 'bytes'
call LoadArray(tempr, dims, size(dims), path)

path = './data/tempr_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempr_gpu)
ALLOCATE(tempr_gpu(dims(1), dims(2), dims(3), dims(4)))
rc = GetDeviceArray(tempr_gpu, dims, size(dims), d_tempr)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempr_gpu, shape(tempr_gpu), size(shape(tempr_gpu)), path)

path = '../mlpo_gpu/data/tempi.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi), ', ', product(shape(tempi))*elementSize, 'bytes'
call LoadArray(tempi, dims, size(dims), path)

path = './data/tempi_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempi_gpu)
ALLOCATE(tempi_gpu(dims(1), dims(2), dims(3), dims(4)))
rc = GetDeviceArray(tempi_gpu, dims, size(dims), d_tempi)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempi_gpu, shape(tempi_gpu), size(shape(tempi_gpu)), path)


tol = 0.000001
call SetTolerance(tol)


!rc = CmpArray(tempr_out, tempr_out_gpu, shape(tempr_out), shape(tempr_out_gpu), size(shape(tempr_out)), size(shape(tempr_out_gpu)))
rc = CmpArray(I_grid_rhat1, I_grid_rhat1_gpu, shape(I_grid_rhat1), shape(I_grid_rhat1_gpu), size(shape(I_grid_rhat1)), size(shape(I_grid_rhat1_gpu)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

!rc = CmpArray(tempi_out, tempi_out_gpu, shape(tempi_out), shape(tempi_out_gpu), size(shape(tempi_out)), size(shape(tempi_out_gpu)))
rc = CmpArray(cen_pat_ccar_ip1, cen_pat_ccar_ip1_gpu, shape(cen_pat_ccar_ip1), shape(cen_pat_ccar_ip1_gpu), size(shape(cen_pat_ccar_ip1)), size(shape(cen_pat_ccar_ip1_gpu)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

rc = CmpArray(tempr, tempr_gpu, shape(tempr), shape(tempr_gpu), size(shape(tempr)), size(shape(tempr_gpu)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

rc = CmpArray(tempi, tempi_gpu, shape(tempi), shape(tempi_gpu), size(shape(tempi)), size(shape(tempi_gpu)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff


if( is_cmd_arg_present("--test") ) print *, "cmdln_utils loaded!"

end


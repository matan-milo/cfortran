program testLib

use UnitTestUtilsDecl

IMPLICIT NONE

integer :: flatSize, i, j, k, elementSize

real*8,dimension(:,:,:,:), allocatable :: tempr
real*8,dimension(:,:,:,:), allocatable :: tempi
real*8,dimension(:,:,:,:), allocatable :: tempr_out
real*8,dimension(:,:,:,:), allocatable :: tempi_out
real*8,dimension(:,:,:,:), allocatable :: tempr_out_gpu
real*8,dimension(:,:,:,:), allocatable :: tempi_out_gpu
real*8,dimension(:,:,:), allocatable :: cen_pat_ccar_ip1
real*8,dimension(:,:,:,:,:), allocatable  :: I_grid_rhat1
integer, dimension(:), allocatable :: ipb
integer, dimension(:), allocatable :: ipe
integer, dimension(:), allocatable :: plp
integer, dimension(:), allocatable :: plt
integer, dimension(:), allocatable :: iColt
integer, dimension(:), allocatable :: nLevels
real*8, dimension(:), allocatable :: k0

integer*8 :: d_I_grid_rhat1, d_tempr, d_tempi, d_tempr_out, d_tempi_out, d_cen_pat_ccar_ip1
integer, allocatable :: dims(:)
character(len=128) :: path

integer :: rc, diff_count, first_diff
integer :: currL, textMode
integer :: GetDeviceArray
integer :: SetDeviceArray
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

rc = get_cmd_arg_val("--level", cmdVal)
read(cmdVal,*) currL
print *, 'requested level is:', currL

path = '../mlpo_gpu/data/tempr'//char(48 + currL)//'.arr'//char(0)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(tempr, dims, size(dims), path)

d_tempr = 0
d_tempr = AddDeviceArray(shape(tempr), size(shape(tempr)))
print *, 'received device array pointer: ', d_tempr

print *, 'SetDeviceArray() called for tempr: ', loc(tempr)
rc = SetDeviceArray(tempr, shape(tempr), size(shape(tempr)), d_tempr)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/tempi'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(tempi, dims, size(dims), path)

d_tempi = 0
d_tempi = AddDeviceArray(shape(tempi), size(shape(tempi)))
print *, 'received device array pointer: ', d_tempi

print *, 'SetDeviceArray() called for tempi: ', loc(tempi)
rc = SetDeviceArray(tempi, shape(tempi), size(shape(tempi)), d_tempi)
print *, 'SetDeviceArray() returned: ', rc


path = '../mlpo_gpu/data/cen_pat_ccar_ip1'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(cen_pat_ccar_ip1(dims(1), dims(2), dims(3)))
call LoadArray(cen_pat_ccar_ip1, dims, size(dims), path)

d_cen_pat_ccar_ip1 = 0
d_cen_pat_ccar_ip1 = AddDeviceArray(shape(cen_pat_ccar_ip1), size(shape(cen_pat_ccar_ip1)))
print *, 'received device array pointer: ', d_cen_pat_ccar_ip1

print *, 'SetDeviceArray() called for cen_pat_ccar_ip1: ', loc(cen_pat_ccar_ip1)
rc = SetDeviceArray(cen_pat_ccar_ip1, shape(cen_pat_ccar_ip1), size(shape(cen_pat_ccar_ip1)), d_cen_pat_ccar_ip1)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/I_grid_rhat1'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(I_grid_rhat1(dims(1), dims(2), dims(3), dims(4), dims(5)))
call LoadArray(I_grid_rhat1, dims, size(dims), path)

d_I_grid_rhat1 = 0
d_I_grid_rhat1 = AddDeviceArray(shape(I_grid_rhat1), size(shape(I_grid_rhat1)))
print *, 'received device array pointer: ', d_I_grid_rhat1

print *, 'SetDeviceArray() called for I_grid_rhat1: ', loc(I_grid_rhat1)
rc = SetDeviceArray(I_grid_rhat1, shape(I_grid_rhat1), size(shape(I_grid_rhat1)), d_I_grid_rhat1)
print *, 'SetDeviceArray() returned: ', rc








Path = '../mlpo_gpu/data/ipb'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(ipb(dims(1)))
call LoadArrayInt(ipb, dims, size(dims), path)

path = '../mlpo_gpu/data/ipe'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(ipe(dims(1)))
call LoadArrayInt(ipe, dims, size(dims), path)

path = '../mlpo_gpu/data/plp'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plp(dims(1)))
call LoadArrayInt(plp, dims, size(dims), path)

path = '../mlpo_gpu/data/plt'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plt(dims(1)))
call LoadArrayInt(plt, dims, size(dims), path)

path = '../mlpo_gpu/data/iCol'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(iColt(dims(1)))
call LoadArrayInt(iColt, dims, size(dims), path)

path = '../mlpo_gpu/data/NL'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(nLevels(dims(1)))
call LoadArrayInt(nLevels, dims, size(dims), path)

path = '../mlpo_gpu/data/k0'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(k0(dims(1)))
call LoadArray(k0, dims, size(dims), path)


if( is_cmd_arg_present("--text_outputs") ) then
    textMode = 1
else
    textMode = 0
end if

call SetTextMode(textMode)


path = '../mlpo_gpu/data/tempr_out'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr_out_gpu(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr_out_gpu), ', ', product(shape(tempr_out_gpu))*8, 'bytes'

d_tempr_out = d_tempr
print *, 'received device array pointer: ', d_tempr_out


path = '../mlpo_gpu/data/tempi_out'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi_out_gpu(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi_out_gpu), ', ', product(shape(tempi_out_gpu))*8, 'bytes'

d_tempi_out = d_tempi
print *, 'received device array pointer: ', d_tempi_out


write (*, 1010) d_tempr
write (*, 1010) d_tempi
write (*, 1010) d_cen_pat_ccar_ip1
write (*, 1010) d_I_grid_rhat1 
write (*, 1010) d_tempr_out
write (*, 1010) d_tempi_out
print *, ipb(1)
print *, ipe(1)
print *, plp(1)
print *, plt(1)
print *, plp(2)
print *, plt(2)
print *, iColt(1)
print *, nLevels(1)
print *, k0(1)

1010 FORMAT (Z16)

call phase_removal(d_tempr, d_tempi, d_cen_pat_ccar_ip1, d_I_grid_rhat1, ipb(1), ipe(1), plp(1), plt(1), plp(2), plt(2), iColt(1), currL, nLevels(1), k0(1))


path = './data/tempr_out'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempr_out_gpu)
rc = GetDeviceArray(tempr_out_gpu, shape(tempr_out_gpu), size(shape(tempr_out_gpu)), d_tempr)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempr_out_gpu, shape(tempr_out_gpu), size(shape(tempr_out_gpu)), path)

path = './data/tempi_out'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempi_out_gpu)
rc = GetDeviceArray(tempi_out_gpu, shape(tempi_out_gpu), size(shape(tempi_out_gpu)), d_tempi)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempi_out_gpu, shape(tempi_out_gpu), size(shape(tempi_out_gpu)), path)

path = '../mlpo_gpu/data/tempr_out'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr_out(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr_out), ', ', product(shape(tempr_out))*8, 'bytes'
call LoadArray(tempr_out, dims, size(dims), path)

path = '../mlpo_gpu/data/tempi_out'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi_out(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi_out), ', ', product(shape(tempi_out))*8, 'bytes'
call LoadArray(tempi_out, dims, size(dims), path)


tol = 0.000001
call SetTolerance(tol)


!rc = CmpArray(tempr_out, tempr_out_gpu, shape(tempr_out), shape(tempr_out_gpu), size(shape(tempr_out)), size(shape(tempr_out_gpu)))
rc = CmpArray(tempr_out, tempr_out_gpu, shape(tempr_out), shape(tempr_out_gpu), size(shape(tempr_out)), size(shape(tempr_out_gpu)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

!rc = CmpArray(tempi_out, tempi_out_gpu, shape(tempi_out), shape(tempi_out_gpu), size(shape(tempi_out)), size(shape(tempi_out_gpu)))
rc = CmpArray(tempi_out, tempi_out_gpu, shape(tempi_out), shape(tempi_out_gpu), size(shape(tempi_out)), size(shape(tempi_out_gpu)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

if( is_cmd_arg_present("--test") ) print *, "cmdln_utils loaded!"

end


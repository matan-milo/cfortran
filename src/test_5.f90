program testLib

use UnitTestUtilsDecl

IMPLICIT NONE

integer :: flatSize, i, j, k, elementSize

real*8,dimension(:,:,:,:),allocatable :: e_f_1r
real*8,dimension(:,:,:,:),allocatable :: e_f_1i
real*8,dimension(:,:,:,:), allocatable :: tempr
real*8,dimension(:,:,:,:), allocatable :: tempi
real*8,dimension(:,:,:,:), allocatable :: tempr_ref
real*8,dimension(:,:,:,:), allocatable :: tempi_ref
real*8,dimension(:,:,:,:), allocatable :: tempr_out
real*8,dimension(:,:,:,:), allocatable :: tempi_out
real*8,dimension(:,:,:,:), allocatable :: tempr_out_ref
real*8,dimension(:,:,:,:), allocatable :: tempi_out_ref
real*8,dimension(:,:,:), allocatable :: cen_pat_ccar_ip1
real*8,dimension(:,:,:,:,:), allocatable  :: I_grid_rhat1
integer, dimension(:), allocatable :: ipb
integer, dimension(:), allocatable :: ipe
integer, dimension(:), allocatable :: plp
integer, dimension(:), allocatable :: plt
integer, dimension(:), allocatable :: iColt
integer, dimension(:), allocatable :: nLevels
real*8, dimension(:), allocatable :: k0

integer*8 :: d_I_grid_rhat1, d_e_f_1r, d_e_f_1i, d_tempr, d_tempi, d_tempr_out, d_tempi_out, d_cen_pat_ccar_ip1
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

path = '../mlpo_gpu/data/e_f_1r'//char(48 + currL)//'.arr'//char(0)
call QueryArray(elementSize, dims, path)
ALLOCATE(e_f_1r(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(e_f_1r, dims, size(dims), path)

d_e_f_1r = 0
d_e_f_1r = AddDeviceArray(shape(e_f_1r), size(shape(e_f_1r)))
print *, 'received device array pointer: ', d_e_f_1r

print *, 'SetDeviceArray() called for e_f_1r: ', loc(e_f_1r)
rc = SetDeviceArray(e_f_1r, shape(e_f_1r), size(shape(e_f_1r)), d_e_f_1r)
print *, 'SetDeviceArray() returned: ', rc




path = '../mlpo_gpu/data/e_f_1i'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(e_f_1i(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(e_f_1i, dims, size(dims), path)

d_e_f_1i = 0
d_e_f_1i = AddDeviceArray(shape(e_f_1i), size(shape(e_f_1i)))
print *, 'received device array pointer: ', d_e_f_1i

print *, 'SetDeviceArray() called for e_f_1i: ', loc(e_f_1i)
rc = SetDeviceArray(e_f_1i, shape(e_f_1i), size(shape(e_f_1i)), d_e_f_1i)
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

path = '../mlpo_gpu/data/iColt'//char(48 + currL)//'.arr'//char(0)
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


path = '../mlpo_gpu/data/tempr_t'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr), ', ', product(shape(tempr))*8, 'bytes'

d_tempr = 0
d_tempr = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_tempr


path = '../mlpo_gpu/data/tempi_t'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi), ', ', product(shape(tempi))*8, 'bytes'

d_tempi = 0
d_tempi = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_tempi




path = '../mlpo_gpu/data/tempr'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr_out(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr_out), ', ', product(shape(tempr_out))*8, 'bytes'

d_tempr_out = 0
d_tempr_out = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_tempr_out


path = '../mlpo_gpu/data/tempi'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi_out(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi_out), ', ', product(shape(tempi_out))*8, 'bytes'

d_tempi_out = 0
d_tempi_out = AddDeviceArray(dims, size(dims))


write (*, 1010) d_e_f_1r
write (*, 1010) d_e_f_1i 
write (*, 1010) d_cen_pat_ccar_ip1
write (*, 1010) d_I_grid_rhat1 
write (*, 1010) d_tempr
write (*, 1010) d_tempi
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

if( (ipe(1) - ipb(1) + 1).gt.4) then
    call agregation(d_e_f_1r, d_e_f_1i, d_cen_pat_ccar_ip1, d_I_grid_rhat1, d_tempr, d_tempi, d_tempr_out, d_tempi_out, ipb(1), ipe(1), plp(1), plt(1), plp(2), plt(2), iColt(1), currL, nLevels(1), k0(1))
else
    print *, "!!!!!!!! LAST LEVEL - transpose is skipped !!!!!!!!!!"
    call agregation(d_e_f_1r, d_e_f_1i, d_cen_pat_ccar_ip1, d_I_grid_rhat1, d_tempr_out, d_tempi_out, d_tempr_out, d_tempi_out, ipb(1), ipe(1), plp(1), plt(1), plp(2), plt(2), iColt(1), currL, nLevels(1), k0(1))
end if

path = './data/tempr'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempr)
rc = GetDeviceArray(tempr, shape(tempr), size(shape(tempr)), d_tempr)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempr, shape(tempr), size(shape(tempr)), path)

path = './data/tempi'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempi)
rc = GetDeviceArray(tempi, shape(tempi), size(shape(tempi)), d_tempi)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempi, shape(tempi), size(shape(tempi)), path)

path = '../mlpo_gpu/data/tempr_t'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr_ref), ', ', product(shape(tempr_ref))*8, 'bytes'
call LoadArray(tempr_ref, dims, size(dims), path)

path = '../mlpo_gpu/data/tempi_t'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi_ref), ', ', product(shape(tempi_ref))*8, 'bytes'
call LoadArray(tempi_ref, dims, size(dims), path)



path = './data/tempr_out'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempr_out)
rc = GetDeviceArray(tempr_out, shape(tempr_out), size(shape(tempr_out)), d_tempr_out)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempr_out, shape(tempr_out), size(shape(tempr_out)), path)

path = './data/tempi_out'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(tempi_out)
rc = GetDeviceArray(tempi_out, shape(tempi_out), size(shape(tempi_out)), d_tempi_out)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(tempi_out, shape(tempi_out), size(shape(tempi_out)), path)

path = '../mlpo_gpu/data/tempr'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempr_out_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempr_out_ref), ', ', product(shape(tempr_out_ref))*8, 'bytes'
call LoadArray(tempr_out_ref, dims, size(dims), path)

path = '../mlpo_gpu/data/tempi'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tempi_out_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(tempi_out_ref), ', ', product(shape(tempi_out_ref))*8, 'bytes'
call LoadArray(tempi_out_ref, dims, size(dims), path)



tol = 0.000001
call SetTolerance(tol)

!rc = CmpArray(tempr_ref, tempr, shape(tempr_ref), shape(tempr), size(shape(tempr_ref)), size(shape(tempr)))
!diff_count = GetDiffCount()
!first_diff = GetFirstDiff()
!print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

!rc = CmpArray(tempi_ref, tempi, shape(tempi_ref), shape(tempi), size(shape(tempi_ref)), size(shape(tempi)))
!diff_count = GetDiffCount()
!first_diff = GetFirstDiff()
!print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff


rc = CmpArray(tempr_out_ref, tempr_out, shape(tempr_out_ref), shape(tempr_out), size(shape(tempr_out_ref)), size(shape(tempr_out)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

rc = CmpArray(tempi_out_ref, tempi_out, shape(tempi_out_ref), shape(tempi_out), size(shape(tempi_out_ref)), size(shape(tempi_out)))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

if( is_cmd_arg_present("--test") ) print *, "cmdln_utils loaded!"

end


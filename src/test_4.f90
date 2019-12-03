program testLib

use UnitTestUtilsDecl

IMPLICIT NONE

integer :: flatSize, i, j, k, elementSize

real*8,dimension(:,:,:,:), allocatable :: tempr
real*8,dimension(:,:,:,:), allocatable :: tempi
real*8,dimension(:,:,:,:),allocatable :: e_f_1r
real*8,dimension(:,:,:,:),allocatable :: e_f_1i
real*8,dimension(:,:,:,:), allocatable :: e_f_1r_ref
real*8,dimension(:,:,:,:), allocatable :: e_f_1i_ref
real*8,dimension(:,:,:,:), allocatable :: e_f_1r_out
real*8,dimension(:,:,:,:), allocatable :: e_f_1i_out
real*8,dimension(:,:,:,:), allocatable :: e_f_1r_out_ref
real*8,dimension(:,:,:,:), allocatable :: e_f_1i_out_ref
integer, dimension(:), allocatable :: ipb
integer, dimension(:), allocatable :: ipe
integer, dimension(:), allocatable :: P
integer, dimension(:), allocatable :: P1
integer, dimension(:), allocatable :: plp
integer, dimension(:), allocatable :: plt
integer, dimension(:), allocatable :: plpm1
integer, dimension(:), allocatable :: pltm1
integer, dimension(:), allocatable :: threadFactor
integer, dimension(:), allocatable :: tileSize
real*8, dimension(:), allocatable :: CC

integer*8 :: d_tempr, d_tempi, d_e_f_1r, d_e_f_1i, d_e_f_1r_out, d_e_f_1i_out
integer, allocatable :: dims(:), dims_ref(:)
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

path = '../mlpo_gpu/data/P'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(P(dims(1)))
call LoadArrayInt(P, dims, size(dims), path)

path = '../mlpo_gpu/data/P1'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(P1(dims(1)))
call LoadArrayInt(P1, dims, size(dims), path)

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

path = '../mlpo_gpu/data/plpm1'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(plpm1(dims(1)))
call LoadArrayInt(plpm1, dims, size(dims), path)

path = '../mlpo_gpu/data/pltm1'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(pltm1(dims(1)))
call LoadArrayInt(pltm1, dims, size(dims), path)

path = '../mlpo_gpu/data/tile_size'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(tileSize(dims(1)))
call LoadArrayInt(tileSize, dims, size(dims), path)

path = '../mlpo_gpu/data/thread_factor'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(threadFactor(dims(1)))
call LoadArrayInt(threadFactor, dims, size(dims), path)

path = '../mlpo_gpu/data/CC'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(CC(dims(1)))
call LoadArray(CC, dims, size(dims), path)


if( is_cmd_arg_present("--text_outputs") ) then
    textMode = 1
else
    textMode = 0
end if

call SetTextMode(textMode)


path = '../mlpo_gpu/data/e_f_1r'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
!dims(4) = dims(4) + 2
ALLOCATE(e_f_1r(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(e_f_1r), ', ', product(shape(e_f_1r))*8, 'bytes'

d_e_f_1r = 0
d_e_f_1r = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_e_f_1r


path = '../mlpo_gpu/data/e_f_1i'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
!dims(4) = dims(4) + 2
ALLOCATE(e_f_1i(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(e_f_1i), ', ', product(shape(e_f_1i))*8, 'bytes'

d_e_f_1i = 0
d_e_f_1i = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_e_f_1i




path = '../mlpo_gpu/data/e_f_1r'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
!dims(4) = dims(4) + 2
ALLOCATE(e_f_1r_out(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(e_f_1r_out), ', ', product(shape(e_f_1r_out))*8, 'bytes'

d_e_f_1r_out = 0
d_e_f_1r_out = AddDeviceArray(dims, size(dims))
print *, 'received device array pointer: ', d_e_f_1r_out


path = '../mlpo_gpu/data/e_f_1i'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
!dims(4) = dims(4) + 2
ALLOCATE(e_f_1i_out(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(e_f_1i_out), ', ', product(shape(e_f_1i_out))*8, 'bytes'

d_e_f_1i_out = 0
d_e_f_1i_out = AddDeviceArray(dims, size(dims))


write (*, 1010) d_tempr
write (*, 1010) d_tempi
write (*, 1010) d_e_f_1r
write (*, 1010) d_e_f_1i 
write (*, 1010) d_e_f_1r_out
write (*, 1010) d_e_f_1i_out
print *, P(1)
print *, P1(1)
print *, ipb(1)
print *, ipe(1)
print *, plp(1)
print *, plt(1)
print *, plpm1(1)
print *, pltm1(1)
print *, tileSize(1)
print *, threadFactor(1)
print *, CC(1)

1010 FORMAT (Z16)

call iterative_4_phase_host_rt(d_tempr, d_e_f_1r_out, d_e_f_1r, CC, P(1), P1(1), ipb(1), ipe(1), plp(1), plt(1), plpm1(1), pltm1(1), tileSize(1), threadFactor(1))
call iterative_4_phase_host_rt(d_tempi, d_e_f_1i_out, d_e_f_1i, CC, P(1), P1(1), ipb(1), ipe(1), plp(1), plt(1), plpm1(1), pltm1(1), tileSize(1), threadFactor(1))

path = './data/e_f_1r'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(e_f_1r)
rc = GetDeviceArray(e_f_1r, shape(e_f_1r), size(shape(e_f_1r)), d_e_f_1r)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(e_f_1r, shape(e_f_1r), size(shape(e_f_1r)), path)

path = './data/e_f_1i'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(e_f_1i)
rc = GetDeviceArray(e_f_1i, shape(e_f_1i), size(shape(e_f_1i)), d_e_f_1i)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(e_f_1i, shape(e_f_1i), size(shape(e_f_1i)), path)

!path = '../mlpo_gpu/data/e_f_1r_t'//char(48 + currL)//'.arr'//char(0)
!DEALLOCATE(dims)
!call QueryArray(elementSize, dims, path)
!ALLOCATE(e_f_1r_ref(dims(1), dims(2), dims(3), dims(4)))
!print *, 'received host array pointer: ', loc(e_f_1r_ref), ', ', product(shape(e_f_1r_ref))*8, 'bytes'
!call LoadArray(e_f_1r_ref, dims, size(dims), path)

!path = '../mlpo_gpu/data/e_f_1i_t'//char(48 + currL)//'.arr'//char(0)
!DEALLOCATE(dims)
!call QueryArray(elementSize, dims, path)
!ALLOCATE(e_f_1i_ref(dims(1), dims(2), dims(3), dims(4)))
!print *, 'received host array pointer: ', loc(e_f_1i_ref), ', ', product(shape(e_f_1i_ref))*8, 'bytes'
!call LoadArray(e_f_1i_ref, dims, size(dims), path)



path = './data/e_f_1r_out'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(e_f_1r_out)
rc = GetDeviceArray(e_f_1r_out, shape(e_f_1r_out), size(shape(e_f_1r_out)), d_e_f_1r_out)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(e_f_1r_out, shape(e_f_1r_out), size(shape(e_f_1r_out)), path)

path = './data/e_f_1i_out'//char(48 + currL)//'_gpu.arr'//char(0)
print *, 'GetDeviceArray() called for dst: ', loc(e_f_1i_out)
rc = GetDeviceArray(e_f_1i_out, shape(e_f_1i_out), size(shape(e_f_1i_out)), d_e_f_1i_out)
print *, 'GetDeviceArray() returned: ', rc
call SaveArray(e_f_1i_out, shape(e_f_1i_out), size(shape(e_f_1i_out)), path)

path = '../mlpo_gpu/data/e_f_1r'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(e_f_1r_out_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(e_f_1r_out_ref), ', ', product(shape(e_f_1r_out_ref))*8, 'bytes'
call LoadArray(e_f_1r_out_ref, dims, size(dims), path)

path = '../mlpo_gpu/data/e_f_1i'//char(48 + currL)//'.arr'//char(0)
DEALLOCATE(dims)
call QueryArray(elementSize, dims, path)
ALLOCATE(e_f_1i_out_ref(dims(1), dims(2), dims(3), dims(4)))
print *, 'received host array pointer: ', loc(e_f_1i_out_ref), ', ', product(shape(e_f_1i_out_ref))*8, 'bytes'
call LoadArray(e_f_1i_out_ref, dims, size(dims), path)



tol = 0.000001
call SetTolerance(tol)

!rc = CmpArray(e_f_1r_ref, e_f_1r, shape(e_f_1r_ref), shape(e_f_1r), size(shape(e_f_1r_ref)), size(shape(e_f_1r)))
!diff_count = GetDiffCount()
!first_diff = GetFirstDiff()
!print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

!rc = CmpArray(e_f_1i_ref, e_f_1i, shape(e_f_1i_ref), shape(e_f_1i), size(shape(e_f_1i_ref)), size(shape(e_f_1i)))
!diff_count = GetDiffCount()
!first_diff = GetFirstDiff()
!print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

dims = shape(e_f_1r_out)
dims(4) = dims(4) - 2

dims_ref = shape(e_f_1r_out_ref)
dims_ref(4) = dims_ref(4) - 2

rc = CmpArray(e_f_1r_out_ref, e_f_1r_out, dims_ref, dims, size(dims_ref), size(dims))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

rc = CmpArray(e_f_1i_out_ref, e_f_1i_out, dims_ref, dims, size(dims_ref), size(dims))
diff_count = GetDiffCount()
first_diff = GetFirstDiff()
print *, 'CmpArray returned: ', rc, ' diff count: ', diff_count, 'first diff: ', first_diff

if( is_cmd_arg_present("--test") ) print *, "cmdln_utils loaded!"

end


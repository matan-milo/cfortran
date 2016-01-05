program testLib

use UnitTestUtilsDecl

IMPLICIT NONE

real*8, dimension(:,:,:,:), allocatable :: NxN
real*8, dimension(:,:,:,:), allocatable :: dst
integer :: flatSize, i, j, k, elementSize
integer, allocatable :: dims(:)
character(len=128) :: path

print *, "allocating..."
ALLOCATE(NxN(3, 1200, 1800, 4))
print *, "assigning..."
do i=1, size(NxN, 4)
    do j=1, size(NxN, 3)
	do k=1, size(NxN, 2)
	    NxN(:, k, j, i) = ((i - 1) * size(NxN, 2) * size(NxN, 1))
	enddo
    enddo
enddo

path = './testArray.arr'//char(0)

call SaveArray(NxN, shape(NxN), size(shape(NxN)), path)
!print *, NxN
call QueryArray(elementSize, dims, path)
print *, "finally: ", dims
ALLOCATE(dst(dims(1), dims(2), dims(3), dims(4)))
call LoadArray(dst, dims, size(dims), path)
print *,"after call to lib - contents of allocated array: "
!print *, dst

!!!!rc = BinCmpArray(src, arr)
!print*, "BinCmpArray returned: ", rc

end


	PROGRAM load_lib
	!This program
	IMPLICIT NONE
	INTEGER, PARAMETER :: LEN = 1000, UB = LEN-1
	INTEGER seq(0:UB)
	INTEGER n
	INTEGER l
	INTEGER*8 pn
	POINTER (pn, l)

	REAL*8, DIMENSION(0:UB) ::  seqf
	INTEGER*8 pf
	REAL*8 f
	POINTER (pf, f)

    	! real*8,DIMENSION(2) :: Az_min_max

	print*
   	print*,'seq = '
	do n = 0, UB, 1
		seq(n) = n
		seqf(n) = n
		print*, 'seq[', n, '] = ', seq(n), ', seqf[', n, '] = ', seqf(n)
	end do

	print*, 'Calling external module...'
	print*
	print*, '---------- external modulde output start ----------'
	print*
	
	n = LEN
	pn = loc(seq)
	pf = loc(seqf)
	!CALL external_processing_i(seq, n, pn)
	CALL external_processing_f(n, pf)

	print*
	print*, '---------- external modulde output  end  ----------'
	print*
500	print*,'Done'
	
	
	print*,'seq = '
	do n = 0, UB, 1
		print*,seqf(n)
	end do

	print*

	END PROGRAM load_lib

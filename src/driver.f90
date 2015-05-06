IMPLICIT NONE
integer :: ip,ii,i,L,nl

	parameter (NL=5)
	integer plp(0:nl)
	integer plt(0:nl)
	integer ipb(0:nl)
	integer ipe(0:nl)
	integer p,p1
	parameter (p=2)
	parameter (p1=1)
real*8, dimension(:,:), allocatable  :: e_f_1r
real*8, dimension(:,:), allocatable  :: e_f_1i
real*8,  dimension(:,:), allocatable  :: tempr,tempi
	real*8 cc(-p+1:p)
integer ipbl,ipel,plpl,pltl,plplm1,pltlm1,plp0,plt0

integer isize

	cc(-p+1)=-6.2500000000000000E-002   
	cc(-p+2)=0.5625000000000000      
        cc(-p+3)=0.5625000000000000       
	cc(-p+4)=-6.2500000000000000E-002


	ipb(5)=342
	ipe(5)=1365
	plp(5)=45
	plt(5)=51

	ipb(4)=86
	ipe(4)=341
	plp(4)=85
	plt(4)=97

	ipb(3)=22
	ipe(3)=85
	plp(3)=165
	plt(3)=189

	ipb(2)=6
	ipe(2)=21
	plp(2)=325
	plt(2)=373

	ipb(1)=2
	ipe(1)=5
	plp(1)=645
	plt(1)=741

	ipb(0)=1
	ipe(0)=1
	plp(0)=1285
	plt(0)=1477
	plp0=plp(0)
	plt0=plt(0)
          isize=40000000/2
!CALL CPU_TIME(T0)
          ALLOCATE(tempr(3,isize))
          ALLOCATE(tempi(3,isize))
          ALLOCATE(e_f_1r(3,isize))
          ALLOCATE(e_f_1i(3,isize))

      do L=NL - 3,NL - 3,1                        ! for all Levels
       PRINT *,'L=',L
        call iterative_1_phase(1, ipe(l) - ipb(l) + 1,plp(l),plt(l),tempr,tempi)
        !call iterative_4_phase_host(p,p1,cc, 1, ipe(l) - ipb(l) + 1,plp(l),plt(l),plp(l-1),plt(l-1),e_f_1r,tempr)
        !call iterative_4_phase_host(p,p1,cc, 1, ipe(l) - ipb(l) + 1,plp(l),plt(l),plp(l-1),plt(l-1),e_f_1i,tempi)
        call iterative_4_phase(p,p1,cc,plp0,plt0,1,ipe(l) - ipb(l) + 1,plp(l),plt(l),plp(l-1),plt(l-1),e_f_1r,e_f_1i,tempr,tempi)
	enddo
	l=NL - 3
        call iterative_out(1,ipe(l) - ipb(l) + 1,plp(l - 1),plt(l - 1),e_f_1r,e_f_1i)

	end

        subroutine iterative_1_phase(ipbl,ipel,plpl,pltl,tempr,tempi)

IMPLICIT NONE
integer i1,i2
integer :: ip,io,ioo,ii,i,L
integer ipbl,ipel,plpl,pltl
real*8 :: tempr(3,ipbl:ipeL,plpl,pltl)
real*8 :: tempi(3,ipbl:ipeL,plpl,pltl)
real rand

       do 21 ip=ipbl,ipel                 ! for all L level patches (small patches)
          do 22 ii=1,PLpL                      ! pattern length phi, coarse (L level)
             do 26 i=1,PLtL                    ! pattern length theta, coarse (L level)
             tempr(1,ip,ii,i)=rand()
             tempr(2,ip,ii,i)=rand()
             tempr(3,ip,ii,i)=rand()
             tempi(1,ip,ii,i)=rand()
             tempi(2,ip,ii,i)=rand()
             tempi(3,ip,ii,i)=rand()
       26   continue
       22   continue

       21   continue
        return
        end

        subroutine iterative_4_phase(p,p1,cc,plp0,plt0,ipbl,ipel,plpl,pltl,plplm1,pltlm1,e_f_1r,e_f_1i,tempr,tempi)
!USE config_obs

IMPLICIT NONE
integer i1,i2
integer :: ip,io,ioo,ii,i
integer ipbl,ipel,plpl,pltl,plplm1,pltlm1,plp0,plt0
real*8 :: tempr(3,ipbl:ipeL,plpl,pltl)
real*8 :: tempi(3,ipbl:ipeL,plpl,pltl)

!transposed operational:
real*8   e_f_1r(3,plplm1,pltlm1,ipbl:ipel)
real*8   e_f_1i(3,plplm1,pltlm1,ipbl:ipel)
!non-transposed with margins:
!real*8   e_f_1r(3,ipbl:ipel,(-1):(plplm1 + 2),pltlm1)
!real*8   e_f_1i(3,ipbl:ipel,(-1):(plplm1 + 2),pltlm1)
!non-transposed no margins:
!real*8   e_f_1r(3,ipbl:ipel,(1):(plplm1),pltlm1)
!real*8   e_f_1i(3,ipbl:ipel,(1):(plplm1),pltlm1)
real*8, dimension(3,(-P+1):PLp0+P,PLt0) :: E_Fr
real*8, dimension(3,(-P+1):PLp0+P,PLt0) :: E_Fi
real*8 tempr1(3,2000,2000)
real*8 tempi1(3,2000,2000)
integer :: mP
	integer p,p1
	real*8 cc(-p+1:p)

        e_f_1r=0
        e_f_1i=0

        !print*,'cc=',cc
        !print*,'ipb,ipe=',ipbl,ipel
        !print*,'plp,plt=',plpl,pltl
        !print*,'p,p1=',p,p1
        !print*,'plp,plt0=',plp0,plt0
       do 2110 ip=ipbL,ipeL                  ! for all L level patches (small patches)
          do  ii=1,PLpL                      ! pattern length phi, coarse (L level)
          do  i=1,PLtL                      ! pattern length phi, coarse (L level)
          tempr1(:,ii,i)=tempr(:,ip,ii,i)
          tempi1(:,ii,i)=tempi(:,ip,ii,i)
        
          enddo
          enddo

          do 221 ii=1,PLpL                      ! pattern length phi, coarse (L level)
             i1=(ii-P1)*2-1                          ! Corresponding row, level L-1 (phi, fine)
             do 27 i=(P1+1),(PLtL-P1)              ! along theta column, coarse
              i2=(i-P1)*2-1                          ! Corresponding column, level L-1 (theta, fine, odd)

              E_Fr(:,i1,i2)=tempr1(:,ii,i)! No Interpolation ODD points
              E_Fi(:,i1,i2)=tempi1(:,ii,i)! No Interpolation ODD points
              
              if((i.eq.2).and.(ii.eq.1).and.(ip.eq.1)) then
		  print*, '>> tempr(', ip, ',', ii ,', ', i, ') = ', tempr1(:, ii, i)
		  print*, '>> E_Fr(', i1, ', ', i2, ') = ', E_Fr(:, i1, i2)
              endif
       27    continue

         do 28 i=(P1+1),(PLtL-P1-1)            ! along theta,coarse (L level)
          i2=(i-P1)*2                            ! along theta,fine, even columns
          E_Fr(:,i1,i2)=0                           ! Initialize
          E_Fi(:,i1,i2)=0                           ! Initialize
          do 29 mP=-P1,P
            E_Fr(:,i1,i2)=E_Fr(:,i1,i2)+CC(mP)*tempr1(:,ii,i+mp)
            E_Fi(:,i1,i2)=E_Fi(:,i1,i2)+CC(mP)*tempi1(:,ii,i+mp)
   29     continue
   28    continue

   221   continue      

	!print*,' plplm1-1=',plplm1-1
        do 34 i=1,PLtLm1                        ! Theta - Column loop
         do 35 ii=1,(PLpLm1-1),2                ! Phi - ODD Row loop
          E_Fr(:,ii+1,i)=0                           ! Initialize EVEN phi points
          E_Fi(:,ii+1,i)=0                           ! Initialize EVEN phi points
          do 32 mP=-P1,P
           E_Fr(:,ii+1,i)=E_Fr(:,ii+1,i)+CC(mP)*E_Fr(:,ii+2*mP,i) ! Interpolation EVEN points
           E_Fi(:,ii+1,i)=E_Fi(:,ii+1,i)+CC(mP)*E_Fi(:,ii+2*mP,i) ! Interpolation EVEN points
   32     continue
   35    continue       ! Phi - ODD Row loop
   34   continue       ! Theta - Column loop

            do i=1,PLtLm1                          ! pattern lengt
           !do  ii=-1,PLpLm1 + 2                          ! pattern length with margins
           do  ii=1,PLpLm1                          ! pattern length
              
              if((i.eq.1).and.(ii.eq.1).and.(ip.eq.1)) then
		  print*, '<< tempr(', ip, ',', ii ,', ', i, ') = ', tempr1(:, ii, i)
		  print*, '<< E_Fr(', ii, ', ', i, ') = ', E_Fr(:, ii, i)
              endif
           !transposed operational:
	   E_F_1r(:,ii,i,ip)=E_Fr(:,ii,i)
           E_F_1i(:,ii,i,ip)=E_Fi(:,ii,i)
           !no transpose:
	   !E_F_1r(:,ip,ii,i)=E_Fr(:,ii,i)
           !E_F_1i(:,ip,ii,i)=E_Fi(:,ii,i)
           enddo
           enddo

   2110   continue        !subdomains

        return
        end
        subroutine iterative_out(ipbl,ipel,plplm1,pltlm1,e_f_1r,e_f_1i)

IMPLICIT NONE
integer i1,i2
integer :: ip,io,ioo,ii,i
integer ipbl,ipel,plpl,pltl,plplm1,pltlm1,plp0,plt0

!transposed operational:
real*8   e_f_1r(3,plplm1,pltlm1,ipbl:ipel)
real*8   e_f_1i(3,plplm1,pltlm1,ipbl:ipel)
!non transposed with margins:
!real*8   e_f_1r(3,ipbl:ipel,(-1):plplm1 + 2,pltlm1)
!real*8   e_f_1i(3,ipbl:ipel,(-1):plplm1 + 2,pltlm1)
!non transposed no margins:
!real*8   e_f_1r(3,ipbl:ipel,(1):plplm1,pltlm1)
!real*8   e_f_1i(3,ipbl:ipel,(1):plplm1,pltlm1)
real*8   defaultVal

	print*,'ipbL,ipeL =',ipbL,ipeL,PLtLm1,PLpLm1 
        i2 = 0
	do 2110 ip=ipbL,ipeL                  ! for all L level patches (small patches)
            do i=1,PLtLm1                          ! pattern lengt
           do  ii=1,PLpLm1                          ! pattern length
	!if(i2.lt.333333) then
	write(33,*) E_F_1r(1,ii,i,ip),E_F_1i(1,ii,i,ip)
	write(33,*) E_F_1r(2,ii,i,ip),E_F_1i(2,ii,i,ip)
	write(33,*) E_F_1r(3,ii,i,ip),E_F_1i(3,ii,i,ip)
       	!endif
	i2 = i2 + 1

	!i2 = 0
	!defaultVal = 0.0
	!do 2110 i=1,PLtLm1                          ! pattern lengt
       	!!do  ii=-1,PLpLm1 + 2                        ! pattern length with margins
       	!do  ii=1,PLpLm1                        ! pattern length
       	!do ip=ipbL,ipeL                  ! for all L level patches (small patches)
	!if(i2.lt.333333) then
	!!if(abs(mod(ii, 2)).eq.0) then
	!write(33,*) E_F_1r(1,ip,ii,i),E_F_1i(1,ip,ii,i)
	!write(33,*) E_F_1r(2,ip,ii,i),E_F_1i(2,ip,ii,i)
	!write(33,*) E_F_1r(3,ip,ii,i),E_F_1i(3,ip,ii,i)
	!!else
	!!write(33,*) defaultVal,defaultVal
	!!write(33,*) defaultVal,defaultVal
	!!write(33,*) defaultVal,defaultVal
	!!endif
	!endif
	!i2 = i2 + 1
        enddo
        enddo
   2110   continue

        return
        end

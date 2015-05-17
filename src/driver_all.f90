IMPLICIT NONE
integer :: ip,ii,i,L,nl
real*8 scale_f
character*20 file_stat

	!parameter (NL=5)
	!integer plp(0:nl)
	!integer plt(0:nl)
	!integer ipb(0:nl)
	!integer ipe(0:nl)
	integer p,p1
	parameter (p=2)
	parameter (p1=1)
integer, dimension(:), allocatable  :: plp,plt,ipb,ipe

real*8, dimension(:,:), allocatable  :: e_f_1r,e_f_tempr
real*8, dimension(:,:), allocatable  :: e_f_1i,e_f_tempi
real*8,  dimension(:,:), allocatable  :: tempr,tempi
	real*8 cc(-p+1:p)
integer ipbl,ipel,plpl,pltl,plplm1,pltlm1,plp0,plt0

integer isize,ilevel

real :: tStart, tEnd

	cc(-p+1)=-6.2500000000000000E-002   
	cc(-p+2)=0.5625000000000000      
        cc(-p+3)=0.5625000000000000       
	cc(-p+4)=-6.2500000000000000E-002


! using precalc table for the ipb,ipe,plp,plt,nl
	open(1,file='configuration_table.txt')
	read(1,*) scale_f
	read(1,*) nl
          ALLOCATE(ipb(0:nl))
          ALLOCATE(ipe(0:nl))
          ALLOCATE(plp(0:nl))
          ALLOCATE(plt(0:nl))
	do l=nl,0,-1
	read(1,*) ipb(l)
	read(1,*) ipe(l)
	read(1,*) plp(l)
	read(1,*) plt(l)
	enddo

	!ipb(5)=342
	!ipe(5)=1365
	!plp(5)=45
	!plt(5)=51

	!ipb(4)=86
	!ipe(4)=341
	!plp(4)=85
	!plt(4)=97

	!ipb(3)=22
	!ipe(3)=85
	!plp(3)=165
	!plt(3)=189

	!ipb(2)=6
	!ipe(2)=21
	!plp(2)=325
	!plt(2)=373

	!ipb(1)=2
	!ipe(1)=5
	!plp(1)=645
	!plt(1)=741

	!ipb(0)=1
	!ipe(0)=1
	!plp(0)=1285
	!plt(0)=1477

	plp0=plp(0)
	plt0=plt(0)
          isize=80000000/2
!CALL CPU_TIME(T0)
          ALLOCATE(tempr(3,isize))
          ALLOCATE(tempi(3,isize))
          ALLOCATE(e_f_1r(3,isize))
          ALLOCATE(e_f_1i(3,isize))
          ALLOCATE(e_f_tempr(3,isize))
          ALLOCATE(e_f_tempi(3,isize))

778	continue
	print*,' enter level to be checked...1 <=  <= ',nl
	read*,ilevel
	if(ilevel.lt.1.or.ilevel.gt.nl) then
	print*,' wrong level. Should be 1<= level<=NL'
	go to 778
	endif
	l=ilevel
        PRINT *,'comparing level=',l

	
! !$acc data create(tempr,tempi,e_f_1r,e_f_1i,e_f_tempr,e_f_tempi)
	call iterative_1_phase(1, ipe(l)- ipb(l) + 1,plp(l),plt(l),tempr,tempi)
! !$acc update  device (tempr,tempi,e_f_1r,e_f_1i,e_f_tempr,e_f_tempi)
        call CPU_TIME(tStart)
! !$acc host_data use_device(tempr,tempi,e_f_1r,e_f_1i,e_f_tempr,e_f_tempi)
	call iterative_4_phase_host(p,p1,cc, 1, ipe(l) - ipb(l) + 1,plp(l),plt(l),plp(l-1),plt(l-1),e_f_1r,tempr, 16, 8)
        call iterative_4_phase_host(p,p1,cc, 1, ipe(l) - ipb(l) + 1,plp(l),plt(l),plp(l-1),plt(l-1),e_f_1i,tempi, 16, 8)
	call CPU_TIME(tEnd)
	print*, "interpolation total elapsed time GPU: ", tEnd - tStart
	if(ilevel.lt.10) then
	write(file_stat,765) ilevel
765	format('times_level_0',i1,'.txt')
	else
	write(file_stat,766) ilevel
766	format('times_level_',i2,'.txt')
	endif
	open(21,file=file_stat)
	write(21,*) tEnd - tStart,"   interpolation total elapsed time GPU "
! !$acc end host_data
! !$acc update self(e_f_1r,e_f_1i)
! !$acc end data

        call CPU_TIME(tStart)
        call iterative_4_phase(p,p1,cc,plp0,plt0,ipb(l),ipe(l),plp(l),plt(l),plp(l-1),plt(l-1),e_f_tempr,e_f_tempi,tempr,tempi)
	call CPU_TIME(tEnd)
	print*, "interpolation total elapsed time CPU: ", tEnd - tStart
	write(21,*) tEnd - tStart,"   interpolation total elapsed time CPU "

        call iterative_comp(ipb(l),ipe(l),plp(l-1),plt(l-1),e_f_1r,e_f_tempr,e_f_1i,e_f_tempi)

	end

        subroutine iterative_1_phase(ipbl,ipel,plpl,pltl,tempr,tempi)

IMPLICIT NONE
integer i1,i2
integer :: ip,io,ioo,ii,i,L
integer ipbl,ipel,plpl,pltl
real*8 :: tempr(3,ipbl:ipeL,plpl,pltl)
real*8 :: tempi(3,ipbl:ipeL,plpl,pltl)
real*8 rand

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

real*8   e_f_1r(3,plplm1,pltlm1,ipbl:ipel)
real*8   e_f_1i(3,plplm1,pltlm1,ipbl:ipel)
real*8, dimension(3,(-P+1):PLp0+P,PLt0) :: E_Fr
real*8, dimension(3,(-P+1):PLp0+P,PLt0) :: E_Fi
!real*8 tempr1(3,2000,2000)
!real*8 tempi1(3,2000,2000)
integer :: mP
	integer p,p1
	real*8 cc(-p+1:p)

        e_f_1r=0
        e_f_1i=0

       do 2110 ip=ipbL,ipeL                  ! for all L level patches (small patches)
          !do  ii=1,PLpL                      ! pattern length phi, coarse (L level)
          !do  i=1,PLtL                      ! pattern length phi, coarse (L level)
          !tempr1(:,ii,i)=tempr(:,ip,ii,i)
          !tempi1(:,ii,i)=tempi(:,ip,ii,i)
        
          !enddo
          !enddo

          do 221 ii=1,PLpL                      ! pattern length phi, coarse (L level)
             i1=(ii-P1)*2-1                          ! Corresponding row, level L-1 (phi, fine)
             do 27 i=(P1+1),(PLtL-P1)              ! along theta column, coarse
              i2=(i-P1)*2-1                          ! Corresponding column, level L-1 (theta, fine, odd)
              !E_Fr(:,i1,i2)=tempr1(:,ii,i)! No Interpolation ODD points
              !E_Fi(:,i1,i2)=tempi1(:,ii,i)! No Interpolation ODD points
              E_Fr(:,i1,i2)=tempr(:,ip,ii,i)! No Interpolation ODD points
              E_Fi(:,i1,i2)=tempi(:,ip,ii,i)! No Interpolation ODD points
       27    continue

         do 28 i=(P1+1),(PLtL-P1-1)            ! along theta,coarse (L level)
          i2=(i-P1)*2                            ! along theta,fine, even columns
          E_Fr(:,i1,i2)=0                           ! Initialize
          E_Fi(:,i1,i2)=0                           ! Initialize
          do 29 mP=-P1,P
            !E_Fr(:,i1,i2)=E_Fr(:,i1,i2)+CC(mP)*tempr1(:,ii,i+mp)
            !E_Fi(:,i1,i2)=E_Fi(:,i1,i2)+CC(mP)*tempi1(:,ii,i+mp)
            E_Fr(:,i1,i2)=E_Fr(:,i1,i2)+CC(mP)*tempr(:,ip,ii,i+mp)
            E_Fi(:,i1,i2)=E_Fi(:,i1,i2)+CC(mP)*tempi(:,ip,ii,i+mp)
   29     continue
   28    continue

   221   continue      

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
           do  ii=1,PLpLm1                          ! pattern length
           E_F_1r(:,ii,i,ip)=E_Fr(:,ii,i)
           E_F_1i(:,ii,i,ip)=E_Fi(:,ii,i)
           enddo
           enddo

   2110   continue        !subdomains

        return
        end
        subroutine iterative_comp(ipbl,ipel,plplm1,pltlm1,a1r,a2r,a1i,a2i)

IMPLICIT NONE
integer i1,i2
integer :: ip,io,ioo,ii,i
integer ipbl,ipel,plpl,pltl,plplm1,pltlm1

real*8   a1r(3,plplm1,pltlm1,ipbl:ipel)
real*8   a2r(3,plplm1,pltlm1,ipbl:ipel)
real*8   a1i(3,plplm1,pltlm1,ipbl:ipel)
real*8   a2i(3,plplm1,pltlm1,ipbl:ipel)
real*8 disrmax,disimax,disr,disi
real*8 vr,vi,vrmax,vimax

	vrmax=0.d0
	vimax=0.d0
	disrmax=0.d0
	disimax=0.d0
       do ip=ipbL,ipeL       
       do i=1,PLtLm1     
       do ii=1,PLpLm1   
	vr=dsqrt(a1r(1,ii,i,ip)**2+a1r(2,ii,i,ip)**2+a1r(3,ii,i,ip)**2)
	vi=dsqrt(a1i(1,ii,i,ip)**2+a1i(2,ii,i,ip)**2+a1i(3,ii,i,ip)**2)
	vrmax=dmax1(vrmax,vr)
	vimax=dmax1(vimax,vi)

	disr=dsqrt((a1r(1,ii,i,ip)-a2r(1,ii,i,ip))**2+(a1r(2,ii,i,ip)-a2r(2,ii,i,ip))**2+(a1r(3,ii,i,ip)-a2r(3,ii,i,ip))**2)
	disi=dsqrt((a1i(1,ii,i,ip)-a2i(1,ii,i,ip))**2+(a1i(2,ii,i,ip)-a2i(2,ii,i,ip))**2+(a1i(3,ii,i,ip)-a2i(3,ii,i,ip))**2)
	disrmax=dmax1(disrmax,disr)
	disimax=dmax1(disimax,disi)
       enddo
       enddo
       enddo
	print*,' max value(real,imag) =',vrmax,vimax
	print*,' max real difference  =',disrmax
	print*,' max imag difference  =',disimax

        return
        end

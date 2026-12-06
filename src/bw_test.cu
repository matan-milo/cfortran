#include <iostream>
#include <stdlib.h> 
#include <time.h>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <math.h>
#include <ctime>
#include <limits>
#include "/usr/local/cuda/include/cuda_runtime_api.h"
#include "/usr/local/cuda/include/nvToolsExt.h"
#include "/usr/local/cuda/include/cuComplex.h"

#include "ext_lib.h"
//#include "../unit_test_utils/src/UnitTestUtils.h"


struct cmplxd
{
    public:
        cuDoubleComplex data;

    public:
        //__host__ __device__ cmplxd() {
        //    make_cuDoubleComplex(0, 0);
        //}

        __host__ __device__ cmplxd &operator =(int src) {
            data.x = src;
            data.y = 0;

            return *this;
        }

        __host__ __device__ cmplxd &operator =(cmplxd &src) {
            data.x = src.data.x;
            data.y = src.data.y;

            return *this;
        }

        __host__ __device__ operator int() const {
            return int(data.x);
        }
};

typedef double element_t;
#define ELEMENT_SIZE_LOG 4
#define ELEMENTS_LOG 22
#define MEM_LOG (34 - ELEMENT_SIZE_LOG)
#define MEM_SIZE ((1) << MEM_LOG)
#define MEM_MASK (MEM_SIZE - 1)
#define MAX_ITR 100000 
#define MAX_GRID_X 50000
#define PAGE_LOG 1
//#define PAGE_SIZE ((1 << PAGE_LOG))
//#define PAGE_MASK (PAGE_SIZE-1)

//cuDoubleComplex& operator << (cuDoubleComplex& lhs, int rhs)
//{
//    lhs = make_cuDoubleComplex(rhs, 0);
//    return lhs;
//}

int bw_test_CPU(int page_log, element_t *p_buff, bool silent = true)
{
	srand(time(NULL));

    int i(0), k(0);
	volatile register int val(0), cntr(0);
	////element_t *p_buff(0);// = new int[MEM_SIZE];
	//element_t *p_buff_seq(0);// = new int[MEM_SIZE];
    //long long rng(1);
    int PAGE_SIZE(1);//(1 << page_log);
    //int n_pages(MEM_SIZE >> page_log);
    int n_elements(1 << ELEMENTS_LOG);
    cudaError_t rc;

    //rc = cudaMallocHost((void **) &p_buff, MEM_SIZE * sizeof(element_t));
    
    if( !silent ) std::cout << MEM_SIZE << "/" << MEM_SIZE * sizeof(element_t) << "elements/bytes of page-locked memory allocated. return code: " << rc << std::endl; 
    
   //rc = cudaMallocHost((void **) &p_buff_seq, MEM_SIZE * sizeof(element_t));
    //std::cout << MEM_SIZE << "/" << MEM_SIZE * sizeof(element_t) << "elements/bytes of page-locked memory allocated. return code: " << rc << std::endl; 

    cntr = 0;
    begin_prof_range("arithmetics for gauge");
	//for(k = 0;k < PAGE_SIZE; k++) {
	    for(i = 0; i < n_elements; i++) {
			//int ofst((rand() & MEM_MASK));
			val = ((i << page_log) + k);
    	    //cntr += val;
  		}
	//}
	end_prof_range("");
	
 	if( !silent ) std::cout << "bw test results for arithmetic gauge " << i * k << " iterations: " << cntr << std::endl;

    cntr = 0;
    begin_prof_range("random write");
	//for(k = 0;k < PAGE_SIZE; k++) {
		for(i = 0; i < n_elements; i++) {
			//int ofst((rand() & MEM_MASK));
			p_buff[(i << page_log) + k] = 1;
  		}
	//}
	end_prof_range("");

    cntr = 0;
    begin_prof_range("random read");
	//for(k = 0;k < PAGE_SIZE; k++) {
		for(i = 0; i < n_elements; i++) {
			//int ofst((rand() & MEM_MASK));
			val = int(p_buff[(i << page_log) + k]);
    	    cntr += val;
  		}
	//}
	end_prof_range("");
	
 	if( !silent ) std::cout << "bw test results for sequence " << i * k << " iterations: " << cntr << std::endl;

#define SEQ_LOG 1
#define SEQ_LEN (1 << SEQ_LOG)

    volatile    int seq_log(SEQ_LOG);    

    cntr = 0;
    begin_prof_range("sequential write");
	for(i = 0; i < (n_elements * PAGE_SIZE * SEQ_LEN); i+=SEQ_LEN) {
		//for(k = 0;k < PAGE_SIZE; k++) {
			//int ofst((rand() & MEM_MASK));
			p_buff[(i >> seq_log) + k] = 1;
  		//}
	}
	end_prof_range("");

    cntr = 0;
    begin_prof_range("sequential read");
	for(i = 0; i < (n_elements * PAGE_SIZE * SEQ_LEN); i+=SEQ_LEN) {
		//for(k = 0;k < PAGE_SIZE; k++) {
			//int ofst((rand() & MEM_MASK));
			val = int(p_buff[(i >> seq_log) + k]);
    	    cntr += val;
  		//}
	}
	end_prof_range("");
	
	if( !silent ) std::cout << "bw test results for sequence " << i * k << " iterations: " << cntr << std::endl;

	////cudaFree(p_buff);
    //cudaFree(p_buff_seq);
	return 0;
}


__global__ void random_read_AR_k(element_t *buff, int elements, int page_log)
{
    long long idx((((blockIdx.y * MAX_GRID_X) + blockIdx.x) * blockDim.x) + threadIdx.x);

    //long long page_idx(idx << page_log);
    //long long cell_idx(page_idx >> MEM_LOG);
    //long long final_idx((page_idx & MEM_MASK) | cell_idx);
    long long final_idx(idx << page_log);

    if( final_idx >= MEM_SIZE ) {
        return;
    }

    if( final_idx < 0 ) {
        return;
    }

    __shared__ element_t dst[256];

    dst[threadIdx.x] = idx;
    //buff[final_idx] = buff[final_idx] + 1;
}

__global__ void random_read_k(element_t *buff, int elements, int page_log)
{
    long long idx((((blockIdx.y * MAX_GRID_X) + blockIdx.x) * blockDim.x) + threadIdx.x);

    //long long page_idx(idx << page_log);
    //long long cell_idx(page_idx >> MEM_LOG);
    //long long final_idx((page_idx & MEM_MASK) | cell_idx);
    long long final_idx(idx << page_log);

    if( final_idx >= MEM_SIZE ) {
        return;
    }

    if( final_idx < 0 ) {
        return;
    }

    __shared__ element_t dst[256];

    dst[threadIdx.x] = buff[final_idx];
    //buff[final_idx] = buff[final_idx] + 1;
}

__global__ void seq_read_k(element_t *buff, long elements, int page_log)
{
    long long idx((((blockIdx.y * MAX_GRID_X) + blockIdx.x) * blockDim.x) + threadIdx.x);

    //long long page_idx(idx & ~((1 << page_log) - 1));
    //long long cell_idx(idx & ((1 << page_log) - 1));
    long long final_idx(idx << page_log);

    if( final_idx >= MEM_SIZE ) {
        return;
    }

    if( final_idx < 0 ) {
        return;
    }

    __shared__ element_t dst[256];

    //printf("idx: %d\n", final_idx);
    dst[threadIdx.x] = buff[idx];
    //buff[final_idx] = buff[final_idx] + 1;
}


__global__ void random_write_AR_k(element_t *buff, int elements, int page_log)
{
    long long idx((((blockIdx.y * MAX_GRID_X) + blockIdx.x) * blockDim.x) + threadIdx.x);

    //long long page_idx(idx << page_log);
    //long long cell_idx(page_idx >> MEM_LOG);
    //long long final_idx((page_idx & MEM_MASK) | cell_idx);
    long long final_idx(idx << page_log);

    if( final_idx >= MEM_SIZE ) {
        return;
    }

    if( final_idx < 0 ) {
        return;
    }
    
    //if( idx < 256 ) {
    //    printf("idx %ld writing to address: %ld\n", idx, final_idx);
    //}

    //buff[final_idx] = 1;
}
__global__ void random_write_k(element_t *buff, int elements, int page_log)
{
    long long idx((((blockIdx.y * MAX_GRID_X) + blockIdx.x) * blockDim.x) + threadIdx.x);

    //long long page_idx(idx << page_log);
    //long long cell_idx(page_idx >> MEM_LOG);
    //long long final_idx((page_idx & MEM_MASK) | cell_idx);
    long long final_idx(idx << page_log);

    if( final_idx >= MEM_SIZE ) {
        return;
    }

    if( final_idx < 0 ) {
        return;
    }
    
    //if( idx < 256 ) {
    //    printf("idx %ld writing to address: %ld\n", idx, final_idx);
    //}

    buff[final_idx] = 1;
}

__global__ void seq_write_k(element_t *buff, long elements, int page_log)
{
    long long idx((((blockIdx.y * MAX_GRID_X) + blockIdx.x) * blockDim.x) + threadIdx.x);

    //long long page_idx(idx & ~((1 << page_log) - 1));
    //long long cell_idx(idx & ((1 << page_log) - 1));
    long long final_idx(idx << page_log);

    if( final_idx >= MEM_SIZE ) {
        return;
    }

    if( final_idx < 0 ) {
        return;
    }

    buff[idx] = 1;
}

int bw_test_GPU(int page_log)
{
    long elements(1 << ELEMENTS_LOG);
    dim3 threads_per_block, blocks_per_grid;  
    
    element_t *dst(0);
    cudaError_t rc(cudaSuccess);

    rc = cudaSetDevice(0);
    if( rc != cudaSuccess ) {
        std::cout << "CUDA dev Error " << rc << std::endl;
    } 
    rc = cudaMalloc((void **) &dst, MEM_SIZE * sizeof(element_t));
    if( rc != cudaSuccess ) {
        std::cout << "cudaMalloc() Error " << rc << std::endl;
        return(-1);
    } 
    std::cout << "device pointer at " << dst << ". size: " << MEM_SIZE * sizeof(element_t) << std::endl;
    rc = cudaMemset(dst, 0, MEM_SIZE * sizeof(element_t));
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << std::endl;
    } 
    
    threads_per_block = 256;
    int blocks(elements + threads_per_block.x - 1);
    blocks_per_grid.x = min((int) (blocks/threads_per_block.x), MAX_GRID_X);
    blocks_per_grid.y = (((blocks/threads_per_block.x) + MAX_GRID_X-1) / MAX_GRID_X);
    std::cout << elements << " elements in grid" << std::endl;
    std::cout << blocks_per_grid.x << " X " << blocks_per_grid.y << " blocks of 256 threads in grid" << std::endl;
    
    std::cout << "starting random write AR test.... ";
    begin_prof_range("r_write_AR");
    random_write_AR_k<<<blocks_per_grid, threads_per_block>>>(dst, elements, page_log);
    rc = cudaDeviceSynchronize();
    end_prof_range("");
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << ": " << cudaGetErrorName(rc) << std::endl;
    } 
    std::cout << "done!" << std::endl;
    
    std::cout << "starting random write test.... " << std::endl;
    begin_prof_range("r_write");
    random_write_k<<<blocks_per_grid, threads_per_block>>>(dst, elements, page_log);
    rc = cudaDeviceSynchronize();
    end_prof_range("");
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << ": " << cudaGetErrorName(rc) << std::endl;
    } 
    std::cout << "done!" << std::endl;
    
    //return 0;
    
    begin_prof_range("r_read_AR");
    random_read_AR_k<<<blocks_per_grid, threads_per_block>>>(dst, elements, page_log);
    rc = cudaDeviceSynchronize();
    end_prof_range("r_read");
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << ": " << cudaGetErrorName(rc) << std::endl;
    } 
    
    begin_prof_range("r_read");
    random_read_k<<<blocks_per_grid, threads_per_block>>>(dst, elements, page_log);
    rc = cudaDeviceSynchronize();
    end_prof_range("r_read");
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << ": " << cudaGetErrorName(rc) << std::endl;
    } 
    /*
    */
    begin_prof_range("s_write");
    seq_write_k<<<blocks_per_grid, threads_per_block>>>(dst, elements, page_log);
    rc = cudaDeviceSynchronize();
    end_prof_range("s_write");
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << ": " << cudaGetErrorName(rc) << std::endl;
    } 
    
    std::cout << "starting sequential read test.... " << std::endl;
    begin_prof_range("s_read");
    seq_read_k<<<blocks_per_grid, threads_per_block>>>(dst, elements, page_log);
    rc = cudaDeviceSynchronize();
    end_prof_range("s_read");
    if( rc != cudaSuccess ) {
        std::cout << "CUDA Error " << rc << ": " << cudaGetErrorName(rc) << std::endl;
    } 

    cudaFree(dst);
    return 0;
}

int main(int argc, char *argv[])
{
    int page_log(PAGE_LOG);
    std::string str_method;
    const int n_itr(1000);
    //get_cmd_arg_val("--page_log2", cmd_val);
    //std::cout << "received arg " << cmd_val << std::endl;
    if( argc < 2 ) {
        std::cout << "ERROR: at least 1 input expected" << std::endl;
    }

    if( argc > 1 ) {
        str_method = argv[1];
    }
        
    if( argc > 2 ) {
        page_log = atoi(argv[2]);
    }

    page_log = std::min(page_log, MEM_LOG - ELEMENTS_LOG);

    std::cout << "received req_method: " << str_method << ", arg: " << page_log << std::endl;
        
    if( str_method == "CPU" ) {
	    cudaError_t rc;
        element_t *p_buff(0);// = new int[MEM_SIZE];
        
        std::cout << "initiating CPU test" << std::endl;
        rc = cudaMallocHost((void **) &p_buff, MEM_SIZE * sizeof(element_t));
        for(int i = 0;i < n_itr;i++) {
            bool silent = (i%100 != 0);
            bw_test_CPU(page_log, p_buff, silent);
            if( !silent ) std::cout << "interation: " << i << "/" << n_itr << std::endl;
        }
	    cudaFree(p_buff);
    }

    else {
        std::cout << "initiating GPU test" << std::endl;
        for(int i = 0;i < 10;i++) {
            bw_test_GPU(page_log);
        }
    }
}


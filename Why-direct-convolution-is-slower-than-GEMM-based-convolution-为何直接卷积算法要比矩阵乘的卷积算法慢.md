_Tingxing Dong is the original author of this article, please quote when you use it in elsewhere （作者原创，转载请注明）._

===============================================================

We assume readers are already super familiar with the two algorithms of solving convolution in deep learning: `im2col & GEMM vs direct convolution (DC)`. If not, please do a google research first before reading this article. 

Suppose I have a `"filter matrix" of size 3 (RGB channel) * 3 (filter height) * 3 (filter width).`
a single `"input image" (CHW storage) of size 3 (RGB channel) * N (height) * N (width).`  
Generally, N >> 3, and assume stride = 1, pad = 0. Then then` output matrix is of size N * N.` 

## Approach 1: im2Col & GEMM. 

### Step 1.1 im2Col: 
The input image will be patched through [im2Col](https://leonardoaraujosantos.gitbooks.io/artificial-inteligence/content/making_faster.html) into a feature matrix B = (row 3 * 3 * 3) * (col  N * N). The filter matrix A layout keeps the same. 
### Step 1.2 GEMM: 
Perform a GEMM operation (C = A * B )  

       If a single filter matrix.
           the filter matrix A:  1 * ( 3 * 3 * 3 ). 
           the feature matrix B:  ( 3 * 3 * 3）* (N*N)
           the output matrix C: 1 * (N*N) 
     
       Generally, the number of filters M > 1. 
            Then the filter matrix is of M * 27.
            The output C is M * (N*N)   

FLOPs of Single precision GEMM  is well known as 2 * M * N * K: 

       FLOPs(floating point operations) = 2 * M * (3*3*3） * （N*N）  = 54*M*N*N
       data access = M*27 + 27* (N*N) + M*N*N = (27+M)*N*N + M*27 
       The computational intensity (CI) is defined as (FLOPs/data) = 54*M*N*N/((27+M)*N*N+27*M).
       if N >> M. then the CI is 54*M*N*N/(27+M)*N*N ~= 54*M/(27+M)
              if M =1, CI is around ~2
              if M =3, CI is around ~5 
              generally, the CI is about ~2*M

## Approach 2: Direct convolution.

Take a sliding window of size (3 * 3 * 3) from the input image and element-wise multiply with a single filter (3 * 3 * 3), and then perform a reduction and write a single element. 

       If single filter.
           For each window, FLOPs is: 54 = 27 (multiplications) + 27(adds) .
           data access = 3 * 3 * 3 (input window) + 3 * 3 * 3 (filter) + 1 = 55 words.  
           The CI = ~2

Generally, the number of filters M > 1. There are about N * N such sliding windows. The total flops is `54*M*N*N`, exactly the same as Approach 1. Because, the filters are the same, the data access = `27 * N * N (windows) + 27 * M (filters) + M * N * N (outputs) =  (27+M)*N*N + M*27` the same as Approach 1 and therefore the CI.

You may think that the Approach 2 is better at first glance, because filters are only read once and reused for every window. However, the fact is the opposite. 

In practice implementation on multi-core and GPU, many windows perform the computation in parallel, where each window needs to load filter from the cache. However, the middle layers filter size in CNN is typically big, like 128 * 3 * 3 * 256 * sizeof(float) >= 1MB Byte. While the L1 cache is 32KB on i7 CPU and  shared memory is 64KB on Pascal GPU. Therefore, filter must be evicted to L2 Cache every time to finish a window.

While in Approach 1, the filter is treated as a matrix and partitioned into blocks whose size are carefully considered to fit the L1 Cache and GPU shared memory. The same partition for the input feature matrix. 
The current blocks can finish all the computation and then move on to next block. The L1 Cache and shared memory was easily and highly taken advantaged. 

For feature matrix, the data locality of approach 2 is much worse than approach 1. The participating elements in each sliding window of size 3 (channel) * 3 (along height) * 3 (along width) are not all consecutive in memory but strided greatly which results in high cache miss. While, in approach 1, the participating elements (organized into blocks)in the transformed feature matrix are coalesced in memory, and especially GPU friendly.    

You may imagine that direct compute is of many individual small GEMMs (which called batched GEMM) rather than a large standard GEMM in approach 1. batched GEMM is memory bound instead of compute bound. 

Therefore, GEMM based approach is much faster than the direct approach even with some memory and computation overhead introduced by im2col. 
        

 


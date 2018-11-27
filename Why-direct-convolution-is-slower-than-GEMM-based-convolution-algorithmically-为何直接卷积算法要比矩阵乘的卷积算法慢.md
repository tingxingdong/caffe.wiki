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

Take a sliding window of (3 * 3 * 3) in the input image and multiply with a single filter (3 * 3 * 3), and to perform an element-wise reduction. 

       If single filter.
           For each window, FLOPs is: 54 = 27 (multiplications) + 27(adds) .
           data access = 3 * 3 * 3 (input window) + 3 * 3 * 3 (filter)  = 54 words.  
           The CI = 1

       Generally, the number of filters M > 1. 
           For each window, FLOPs is 54*M. data access = (M+1)*27. 
           Then CI= 2*M/M+1 = ~2

There are about N * N exactly such windows. The total flops is `54*M*N*N`, exactly the same as Approach 1.
However, because both the FLOPs and data access scale with N * N, the CI remains the same. 
 
The GEMM based convolution's computational intensity is around ~2*M much higher than direct convolution based approach ~2. 
Therefore, GEMM based approach is much faster than the direct approach algorithmically even with some memory and computation overhead introduced by im2col. 
        

 


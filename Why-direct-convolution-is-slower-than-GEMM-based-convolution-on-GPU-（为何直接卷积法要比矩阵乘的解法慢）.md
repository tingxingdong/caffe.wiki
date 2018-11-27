We assume readers are already super familiar with the two algorithms: im2col & GEMM and direct convolution (DC),  in deep learning. If not, please do a google research first. 

Here, we algorithmically compare the two approaches. 
Suppose I have a "filter matrix" is 3 (RGB channel) * 3 (filter height) * 3 (filter width).
a single "input image" (CHW storage) is 3 (RGB channel) * N (height) * N (width).  
If N >> 3, and stride = 1, pad = 0. Then then output feature map is N * N. 

## Approach 1: im2Col & GEMM. 

### Step 1.1: 
the input image will be patched through into a feature matrix B = (row 3 * 3 * 3) * (col  N * N). The filter matrix "A" keeps the same. 
### Step 1.2: 
perform the GEMM operation (C = A * B )  

       If a single filter matrix.
           the filter matrix A:  1 * ( 3 * 3 * 3 ). 
           the feature matrix B:  ( 3 * 3 * 3）* (N*N)
           the output matrix C: 1 * (N*N) 
     
       Generally, if the number of filters is M > 1. 
            Then the filter matrix is of M * 27.
            The output C is M * (N*N)   

Complexity of GEMM is super easy to write down (2 * M * N * K) : 

       FLOPs(floating point operations) = 2 * M * (3*3*3） * （N*N）  = 54*M*N*N
       data access = M*27 + 27* (N*N) + M*N*N = (27+M)*N*N + M*27 
       The computation intensity (CI) is defined as (FLOPs/data) = 54*M*N*N/((27+M)*N*N+27*M).
       if N >> M. then the CI is 54*M*N*N/(27+M)*N*N = 54*M/(27+M)
              if M =1, CI is around 2
              if M =3, CI is around 5 
              generally, the CI is about 2*M

## Approach 2: Direct convolution.

### Step 2.1: 
Take a sliding window of (3 * 3 * 3) in the input image and multiply with a single filter (3 * 3 * 3), and to perform an element-wise reduction. 

`For each window, FLOPs is: 54 = 27 (multiplications) + 27(adds). `
      `data access = 3 * 3 * 3 (input window) + 3 * 3 * 3 (filter)  = 54 words. `
      `The CI = 1 `

 `If if the number of filters is M > 1.  
  For each window, FLOPs is M*54. data access = (M+1)*27. 
 Then CI= 2*M/M+1 = 2 `

       FLOPs(floating point operations) = 2 * M * (3*3*3） * （N*N）  = 54*M*N*N
       data access = M*27 + 27* (N*N) + M*N*N = (27+M)*N*N + M*27 
       The computation intensity (CI) is defined as (FLOPs/data) = 54*M*N*N/((27+M)*N*N+27*M).
       if N >> M. then the CI is 54*M*N*N/(27+M)*N*N = 54*M/(27+M)
              if M =1, CI is around 2
              if M =3, CI is around 5 
              generally, the CI is about 2*M

### Step 2.2：As N is sufficiently large, then there are about N * N exactly such windows.  
The FLOPs and data access just scale with N * N, then the CI does not change.
 

        

 


// Map signed residuals to unsigned values for escape coding.
__device__ unsigned zz(int r){return r>=0 ? 2U*r : 2U*(-r)-1U;}
// Scan one pixel per thread to count or write interval residuals.
extern "C" __global__ void scan(const unsigned char* in, int nf, int start,
 int carry, const int* order, int* last, unsigned short* prev,
 unsigned int* counts, unsigned int* lengths, unsigned int* nes,
 const unsigned int* eo, const unsigned int* bo, unsigned char* tags,
 unsigned char* esc, unsigned char* planes, int emit, int* error){
 int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=100000)return;
 int p=order[i], l=last[p], v=carry?prev[p]:0;
 unsigned n=0, nb=0, ne=0, neg=0;
 unsigned e=emit?eo[i]:0,b=emit?bo[i]:0;
 for(int f=0;f<nf;f++){
  if(!((in[f*12500+(249-p/400)*50+((p%400)>>3)]>>(p&7))&1))continue;
  int t=start+f,g=(n==0 && (!carry || l<0))?f+1:t-l;
  if(g<=0 || g>65535){atomicExch(error,1);return;}
  int r=g-v; unsigned tag;
  if(r==0)tag=0;
  else if(r==1 || r==-1){unsigned s=r<0;tag=1+(s^(1-neg));neg=s;}
  else {tag=3;neg=0;ne++;unsigned z=zz(r);
   do {unsigned char c=z&127;z>>=7;if(z)c|=128;
    if(emit)esc[b++]=c; nb++;}while(z);
  }
  if(emit)tags[e++]=tag;
  n++;v=g;l=t;
 }
 if(emit){if(n){last[p]=l;prev[p]=v;}planes[p]=n&255;planes[100000+p]=n>>8;}
 else {counts[i]=n;lengths[i]=nb;nes[i]=ne;}
}
// Pack four two-bit tags into each output byte.
extern "C" __global__ void pack(const unsigned char* tags,unsigned char* out,unsigned n){
 unsigned i=blockIdx.x*blockDim.x+threadIdx.x,j=4*i;if(j>=n)return;
 unsigned char v=0;for(unsigned k=0;k<4 && j+k<n;k++)v|=tags[j+k]<<(2*k);out[i]=v;
}

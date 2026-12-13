// Nightjar | sparse paired-perspective NNUE trainer. Compiled by NVRTC.
// The caller supplies H, B, F, OB. A whole position is evaluated in one CTA.
#define M (B*F*H)
#define READ (2*H+1)
#define T (M+H+READ*OB)
#define BASE (F*H)
#define THREADS 256
#define GROUP (H/THREADS)
struct Row{
 unsigned long long occ,pc[2];short score;
 unsigned char target,wk,bk,count,ply,rule;
};
static_assert(sizeof(Row)==32,"packed input size");
__device__ __forceinline__ int house(int square){
 const int r=square>>3,x=square&3;
 const int v=r<2?r*4+x:r<4?8+2*(r-2)+x/2:r<6?12+x/2:14+x/2;
 return v%B;
}
__device__ __forceinline__ float sumlane(float v){
 #pragma unroll
 for(int s=16;s;s>>=1)v+=__shfl_down_sync(0xffffffff,v,s);
 return v;
}
__device__ __forceinline__ float clampf(float f,float l,float h){return fminf(fmaxf(f,l),h);}
__device__ __forceinline__ float quant(float f,float q){return nearbyintf(f*q)/q;}
__device__ __forceinline__ float accum(float x){return clampf(x,0.f,1.f);}
// NJ_INSERT
#ifndef LIMIT
#define LIMIT T
#endif
template<bool TRAIN,bool QUANT> __device__ void compute(const Row* in,const float* __restrict__ w,float* grad,float mix,float* metric){
 const int idx=threadIdx.x;
#ifdef NJ_HORIZON
 __shared__ Contact edge;__shared__ Hidden deep;
 float pairs[GROUP],du[GROUP],dv[GROUP];
#endif
 __shared__ int mine[32],his[32],n,oi;
 __shared__ float cp,outcome,sums[8],slope;
 if(idx==0){
   const Row d=in[blockIdx.x];
   int stm=d.target>>2;
   int ks=d.wk,kt=d.bk;
   const int a=ks&4?7:0,b=56^(kt&4?7:0);
   const int l=F*house(ks^a),r=F*house(kt^b);
   unsigned long long m=d.occ;
#ifdef NJ_HORIZON
   edge.occ=m;edge.wm=a;edge.bm=b;edge.stm=stm;edge.count=0;
#endif
   int k=0;
   while(m){
     int sq=__ffsll(m)-1;m&=m-1;
     int piece=(d.pc[k>>4]>>(4*(k&15)))&15;
     int j=piece>=6?piece-6:piece+6;
     int x=(l+piece*64+(sq^a))*H,y=(r+j*64+(sq^b))*H;
#ifdef NJ_HORIZON
     edge.sq[k]=sq;edge.pcs[k]=piece;
#endif
     mine[k]=stm?y:x;his[k]=stm?x:y;k++;
   }
#ifdef NJ_HORIZON
   edge.n=k;
#endif
   n=k;oi=M+H+((max(k-5,0)*OB)/28)*READ;
   cp=d.score*(1.0f/400.0f);outcome=(d.target&3)*.5f;
 }
 __syncthreads();
#ifdef NJ_HORIZON
 gather(edge);
 const int bucket=(oi-(M+H))/READ;
#endif
 float u[GROUP],v[GROUP];
 #pragma unroll
 for(int j=0;j<GROUP;j++){
   const float q=w[M+idx+j*THREADS];
   u[j]=v[j]=QUANT?quant(q,255):q;
 }
 #pragma unroll 2
 for(int i=0;i<n;i++){
   const int a=mine[i]+idx,b=his[i]+idx;
   #pragma unroll
   for(int j=0;j<GROUP;j++){
     float x=w[a+j*THREADS],y=w[b+j*THREADS];
     u[j]+=QUANT?quant(x,255):x;v[j]+=QUANT?quant(y,255):y;
   }
 }
#ifdef NJ_HORIZON
 if(idx<SX){
    float x0=0,x1=0;
    for(int i=0;i<edge.count;i++){
      const float x=w[T+edge.row[0][i]*SX+idx],y=w[T+edge.row[1][i]*SX+idx];
      x0+=QUANT?quant(x,255):x;x1+=QUANT?quant(y,255):y;
    }
    u[0]+=x0;v[0]+=x1;
 }
 deepValue<QUANT>(deep,w,bucket,u,v,pairs);
#endif
 float z=0,uw[GROUP],vw[GROUP];
 #pragma unroll
 for(int j=0;j<GROUP;j++){
   float x=w[oi+idx+j*THREADS],y=w[oi+idx+j*THREADS+H];
   uw[j]=QUANT?quant(x,160):x;vw[j]=QUANT?quant(y,160):y;
   float a=accum(u[j]),b=accum(v[j]);
   z=fmaf(a*a,uw[j],fmaf(b*b,vw[j],z));
 }
 z=sumlane(z);if((idx&31)==0)sums[idx>>5]=z;
 __syncthreads();
 if(idx<32){
   z=sumlane(idx<8?sums[idx]:0.f);
   if(idx==0){
     z+=w[oi+2*H];
#ifdef NJ_HORIZON
     z+=deep.value;
#endif
     const float truth=1.f/(1.f+__expf(-cp)),y=truth*(1.f-mix)+outcome*mix;
     const float p=1.f/(1.f+__expf(-z));
     float err=p-y;
     if(TRAIN){
#ifdef NJ_LUMEN
       // The gradient of half squared probability error plus 0.024 times
       // cross-entropy. Reduce the effect of the numerous easy converted
       // endings and retain a gradient for a confident wrong prediction.
       const float context=.865f+.012f*n;
       const float importance=1.13f-1.36f*(truth-.5f)*(truth-.5f);
       slope=context*importance*err*(p*(1.f-p)+.024f);
#elif defined(NJ_HORIZON)
       slope=err*(p*(1.f-p)+.0075f);
#else
       slope=err*p*(1.f-p);
#endif
#ifdef NJ_FOCUS
       // Phase-balanced challenge run. Preserve every original position and
       // label and change only the contribution to the training gradient.
       // Validation below uses equal weights for an unbiased comparison.
       slope*=n>=25?1.50f:n>=17?1.12f:n>=10?.82f:.70f;
#endif
       atomicAdd(grad+oi+2*H,slope);
     }else{
       float* out=metric+blockIdx.x*4;
       out[0]=(p-truth)*(p-truth);out[1]=(p-outcome)*(p-outcome);
       out[2]=err*err;out[3]=z;
     }
   }
 }
 if(!TRAIN)return;
 __syncthreads();
#ifdef NJ_HORIZON
 deepGradient(deep,w,bucket,pairs,grad,slope,du,dv,u,v);
#endif
 #pragma unroll
 for(int j=0;j<GROUP;j++){
   int index=idx+j*THREADS;
   float a=u[j],b=v[j];
   if(a>0)atomicAdd(grad+oi+index,slope*accum(a)*accum(a));
   if(b>0)atomicAdd(grad+oi+H+index,slope*accum(b)*accum(b));
#ifdef NJ_HORIZON
   u[j]=(a>0&&a<1)?(2*slope*uw[j]*a+du[j]):0.f;
   v[j]=(b>0&&b<1)?(2*slope*vw[j]*b+dv[j]):0.f;
#else
   u[j]=(a>0&&a<1)?2*slope*uw[j]*a:0.f;
   v[j]=(b>0&&b<1)?2*slope*vw[j]*b:0.f;
#endif
   if(u[j]+v[j]!=0)atomicAdd(grad+M+index,u[j]+v[j]);
 }
#ifdef NJ_HORIZON
 if(idx<SX){
    for(int i=0;i<edge.count;i++){
      if(u[0])atomicAdd(grad+T+edge.row[0][i]*SX+idx,u[0]);
      if(v[0])atomicAdd(grad+T+edge.row[1][i]*SX+idx,v[0]);
    }
 }
#endif
 for(int i=0;i<n;i++){
   const int a=mine[i]+idx,b=his[i]+idx;
   #pragma unroll
   for(int j=0;j<GROUP;j++){
     if(u[j]!=0)atomicAdd(grad+a+j*THREADS,u[j]);
     if(v[j]!=0)atomicAdd(grad+b+j*THREADS,v[j]);
   }
 }
}
extern "C" __global__ void flight(const Row* rows,const float* w,float* gr,float mix){
 compute<true,false>(rows,w,gr,mix,nullptr);
}
extern "C" __global__ void measure(const Row* rows,const float* w,float* log,float mix){
 compute<false,true>(rows,w,nullptr,mix,log);
}
extern "C" __global__ void exact(const Row* rows,const float* w,float* log,float mix){
 compute<false,false>(rows,w,nullptr,mix,log);
}
// AdamW on factored inputs. The shared term is fitted to the sum over
// all buckets, then folded with each residual before the next minibatch.
__device__ __forceinline__ float step(float* w,float* mom,float* var,int i,float g,float rate,float decay,float clip){
 const float m=mom[i]=.90f*mom[i]+.10f*g;
 const float v=var[i]=.999f*var[i]+.001f*g*g;
 const float q=w[i]*decay-rate*m*rsqrtf(v+1.e-18f);
 return w[i]=clampf(q,-clip,clip);
}
extern "C" __global__ void update(float* actual,float* grad,float* w,float* first,float* second,float rate,float inv,float decay){
 int x=blockIdx.x*blockDim.x+threadIdx.x;
 if(x<BASE){
   float g=0;
   #pragma unroll
   for(int k=0;k<B;k++)g+=grad[k*BASE+x];
   float base=step(w,first,second,LIMIT+x,g*inv,rate,decay,1.3f);
   #pragma unroll 2
   for(int k=0;k<B;k++){
     int i=k*BASE+x;
     float c=step(w,first,second,i,grad[i]*inv,rate*.5f,decay,.96f);
     actual[i]=c+base;grad[i]=0.f;
   }
 }else if(x<BASE+H){
   int i=M+x-BASE;
   actual[i]=step(w,first,second,i,grad[i]*inv,rate,decay,1.35f);grad[i]=0.f;
 }else if(x<BASE+H+READ){
   int j=x-(BASE+H);
   float g=0;for(int k=0;k<OB;k++)g+=grad[M+H+k*READ+j];
   float base=step(w,first,second,LIMIT+BASE+j,g*inv,rate,decay,.74f);
   for(int k=0;k<OB;k++){
     int i=M+H+k*READ+j;
     float c=step(w,first,second,i,grad[i]*inv,rate*.54f,decay,.69f);
     actual[i]=clampf(c+base,-.789f,.789f);grad[i]=0.f;
   }
 }
#ifdef NJ_HORIZON
 else{
   int i=x-BASE-H-READ+T;
   if(i<LIMIT){
      const bool projection=i>=AUX&&i<OUTER;
      const float per=i<AUX?.664f:projection?.769f:.875f;
      float clip=i<AUX?.925f:projection?(.246f):2.42f;
      float z=step(w,first,second,i,grad[i]*inv,rate*per,decay,clip);
      actual[i]=projection?quant(z,512.f):z;grad[i]=0.f;
   }
 }
#endif
}

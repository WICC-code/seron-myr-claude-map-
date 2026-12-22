/* Landscape evolution on a square grid: priority-flood drainage, implicit
   stream-power incision (Braun & Willett), a talus limit and hillslope creep.
   fixed[] cells (sea, lakes) are base levels and never move. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
typedef struct{float z;int32_t i;}Node;
static Node*H;static long hn;
static inline void push(float z,int32_t i){long k=hn++;while(k){long p=(k-1)>>1;if(H[p].z<=z)break;H[k]=H[p];k=p;}H[k].z=z;H[k].i=i;}
static inline Node pop(void){Node t=H[0],l=H[--hn];long k=0;for(;;){long c=2*k+1;if(c>=hn)break;if(c+1<hn&&H[c+1].z<H[c].z)c++;if(H[c].z>=l.z)break;H[k]=H[c];k=c;}H[k]=l;return t;}
static inline uint32_t hsh(uint32_t x){x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;return x^(x>>16);}
/* dx km; U km uplift per step; K erodibility per cell; Q runoff per cell; talus max slope */
void evolve(float*z,const uint8_t*fixed,const float*U,const float*K,const float*Q,const float*talus,
            float*A,int W,int Hh,float dx,float creep,int steps){
  long n=(long)W*Hh;H=malloc(sizeof(Node)*(n+8));
  int32_t*ord=malloc(4*n),*rec=malloc(4*n);uint8_t*st=malloc(n);float*f=malloc(4*n);
  const int ox[8]={1,-1,0,0,1,1,-1,-1},oy[8]={0,0,1,-1,1,-1,1,-1};
  for(int s=0;s<steps;s++){
    hn=0;memset(st,0,n);long m=0;
    for(long i=0;i<n;i++){f[i]=z[i];rec[i]=-1;}
    for(int y=0;y<Hh;y++)for(int x=0;x<W;x++){long i=(long)y*W+x;
      if(fixed[i]){int e=(x==0||y==0||x==W-1||y==Hh-1);
        for(int k=0;k<8&&!e;k++)if(!fixed[i+oy[k]*(long)W+ox[k]])e=1;
        if(e){push(f[i],i);st[i]=1;}else st[i]=3;
      }else if(x==0||y==0||x==W-1||y==Hh-1){push(f[i],i);st[i]=1;}}
    while(hn){Node c=pop();long i=c.i;int x=i%W,y=i/W;st[i]=2;ord[m++]=i;
      float best=-1;int32_t br=-1;int border=(x==0||y==0||x==W-1||y==Hh-1);
      for(int k=0;k<8;k++){int a=x+ox[k],b=y+oy[k];if(a<0||b<0||a>=W||b>=Hh)continue;
        long j=(long)b*W+a;
        if(st[j]==2){if(!fixed[i]&&!border){float d=k<4?1.f:1.41421356f;
            float g=(f[i]-f[j])/d*(1.f+.95f*((hsh(i*8u+k+(s/9)*977u)&1023)/1023.f-.5f));
            if(f[j]<=f[i]&&g>best){best=g;br=j;}}}
        else if(st[j]==0){st[j]=1;if(f[j]<=f[i])f[j]=f[i]+1e-6f+f[i]*2e-7f;push(f[j],j);}}
      rec[i]=br;}
    for(long i=0;i<n;i++)A[i]=Q[i]*dx*dx;
    for(long k=m-1;k>=0;k--){long i=ord[k];if(rec[i]>=0)A[rec[i]]+=A[i];}
    for(long k=0;k<m;k++){long i=ord[k],r=rec[i];if(r<0||fixed[i])continue;
      long ax=i%W-r%W,ay=i/W-r/W;float d=dx*((ax&&ay)?1.41421356f:1.f);
      float F=K[i]*sqrtf(A[i])/d,v=z[i]+U[i];
      if(v>z[r])v=(v+F*z[r])/(1.f+F);else v=z[r]+1e-5f;
      float lim=z[r]+talus[i]*d;if(v>lim)v=lim;z[i]=v;}
    if(creep>0){memcpy(f,z,4*n);
      for(int y=1;y<Hh-1;y++)for(long i=(long)y*W+1;i<(long)y*W+W-1;i++)if(!fixed[i]){
        float l=(f[i-1]+f[i+1]+f[i-W]+f[i+W])*.2f+(f[i-W-1]+f[i-W+1]+f[i+W-1]+f[i+W+1])*.05f-f[i];
        z[i]+=creep*l;}}
  }
  free(H);free(ord);free(rec);free(st);free(f);
}
/* Horizon-based sky visibility (ao) and sun shadow, heights already scaled to cells. */
void light(const float*z,float*ao,float*sh,int W,int H2,float lx,float ly,float lz,int R){
  const int D=12;float cs[12],sn[12];for(int k=0;k<D;k++){cs[k]=cosf(k*6.2831853f/D);sn[k]=sinf(k*6.2831853f/D);}
  float lh=sqrtf(lx*lx+ly*ly),tx=lx/lh,ty=ly/lh,ts=lz/lh;
  for(int y=0;y<H2;y++)for(int x=0;x<W;x++){long i=(long)y*W+x;float s=0;
    for(int k=0;k<D;k++){float t=0;for(float r=1.5f;r<R;r*=1.6f){int a=x+(int)lrintf(cs[k]*r),b=y+(int)lrintf(sn[k]*r);
        if(a<0||b<0||a>=W||b>=H2)break;float g=(z[(long)b*W+a]-z[i])/r;if(g>t)t=g;}
      s+=1.f/(1.f+t*t);}
    ao[i]=s/D;float o=-9;for(float r=2;r<R*1.6f;r*=1.28f){int a=x+(int)lrintf(tx*r),b=y+(int)lrintf(ty*r);
      if(a<0||b<0||a>=W||b>=H2)break;float g=(z[(long)b*W+a]-z[i])/r-ts;if(g>o)o=g;}
    float q=1-(o+.10f)/.35f;sh[i]=q<0?0:q>1?1:q;}
}

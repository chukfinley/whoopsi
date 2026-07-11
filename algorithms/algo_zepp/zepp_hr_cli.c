/* zepp_hr_cli.c — batch HR->hypnogram via the REAL Zepp HeartRateClass::sleep_stage.
 * Reads a binary night file, runs the HR stager per night, writes per-minute stage codes.
 * Input  (argv[1]): int32 N; per night: int32 nlen,start,stop,remflag; nlen f64 HR; nlen u8 activity.
 * Output (argv[2]): int32 N; per night: int32 nlen; nlen u8 stage (5=Deep,4=Light,8=REM,7=Awake,0=none).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void _ZN14HeartRateClassC1Ev(void*);
extern void _ZN14HeartRateClass17setSampleIntervalEi(void*,int);
extern void _ZN14HeartRateClass11sleep_stageEP8dataItemRNSt6__ndk16vectorIdNS2_9allocatorIdEEEEiii(
    void*,uint8_t*,void*,int,int);
typedef struct { double* begin; double* end; double* cap; } vecd;

static size_t rd(FILE*f,void*p,size_t n){return fread(p,1,n,f);}
int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: %s in.bin out.bin\n",argv[0]);return 2;}
  FILE* in=fopen(argv[1],"rb"); FILE* out=fopen(argv[2],"wb");
  if(!in||!out){fprintf(stderr,"file open fail\n");return 2;}
  int32_t N; rd(in,&N,4); fwrite(&N,4,1,out);
  for(int k=0;k<N;k++){
    int32_t nlen,start,stop,remflag;
    rd(in,&nlen,4); rd(in,&start,4); rd(in,&stop,4); rd(in,&remflag,4);
    double* hr=malloc(sizeof(double)*nlen);
    uint8_t* act=malloc(nlen);
    rd(in,hr,sizeof(double)*nlen);
    rd(in,act,nlen);
    void* obj=calloc(1,0x1000);
    _ZN14HeartRateClassC1Ev(obj);
    _ZN14HeartRateClass17setSampleIntervalEi(obj,1);
    *(int*)((char*)obj+0x450)=remflag?1:0;   /* rem detection flag */
    vecd v={hr,hr+nlen,hr+nlen};
    *(double**)((char*)obj+0x88)=hr;*(double**)((char*)obj+0x90)=hr+nlen;*(double**)((char*)obj+0x98)=hr+nlen;
    uint8_t* di=calloc(1,(size_t)nlen*8);
    for(int i=0;i<nlen;i++){ di[i*8]=0; di[i*8+2]=act[i]; }  /* mode!=7, activity byte */
    if(stop>start+1 && start>=0 && stop<nlen)
      _ZN14HeartRateClass11sleep_stageEP8dataItemRNSt6__ndk16vectorIdNS2_9allocatorIdEEEEiii(obj,di,&v,start,stop);
    uint8_t* outbuf=malloc(nlen);
    for(int i=0;i<nlen;i++) outbuf[i]=di[i*8];
    fwrite(&nlen,4,1,out); fwrite(outbuf,1,nlen,out);
    free(hr);free(act);free(di);free(outbuf);free(obj);
  }
  fclose(in);fclose(out);
  return 0;
}

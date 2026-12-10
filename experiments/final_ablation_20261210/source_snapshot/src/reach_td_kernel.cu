// Each CUDA thread owns one episode. Concurrent episodes share their learned
// tuple values through atomic TD(0) updates. There is no move search.
typedef unsigned long long Board;
typedef unsigned int U32;

__device__ Board transpose(Board x) {
    Board a = (x & 0xF0F00F0FF0F00F0FULL) |
              ((x & 0x0000F0F00000F0F0ULL)<<12) | ((x & 0x0F0F00000F0F0000ULL)>>12);
    return (a & 0xFF00FF0000FF00FFULL) | ((a & 0x00FF00FF00000000ULL)>>24) |
           ((a & 0x00000000FF00FF00ULL)<<24);
}
__device__ unsigned row(Board b, int i) { return (b >> (16*i)) & 65535; }
__device__ float row_value(Board b, const float* base) {
    return base[row(b,0)] + base[row(b,1)] + base[row(b,2)] + base[row(b,3)];
}
__device__ Board slide(Board b, Board t, int a, const int* slides, const int* gains, int &gain) {
    Board x = a & 1 ? b : t;
    int direction = a == 1 || a == 2 ? 65536 : 0;
    Board out = 0;
    gain = 0;
    #pragma unroll
    for (int i=0; i<4; i++) {
        unsigned r = row(x,i);
        out |= (Board)slides[direction+r] << (16*i);
        gain += gains[r];
    }
    return a & 1 ? out : transpose(out);
}
__device__ U32 random32(U32 &s) { s^=s<<13; s^=s>>17; s^=s<<5; return s; }
__device__ Board spawn(Board b, U32 &rng) {
    Board holes=~(b | (b>>1) | (b>>2) | (b>>3)) & 0x1111111111111111ULL;
    int n=__popcll(holes);
    if (!n) return b;
    int k=__umulhi(random32(rng),(U32)n);
    for (int j=0; j<k; j++) holes &= holes-1;
    Board cell=holes & -holes;
    return b | (random32(rng) < 429496730U ? cell<<1 : cell);
}
__device__ int peak(Board b) {
    int p=0;
    #pragma unroll
    for (int i=0;i<16;i++) p=max(p,(int)((b>>(4*i))&15));
    return p;
}

// Generated specialization of all n-tuple coordinates, including D4 transforms.
@TUPLES@
#ifndef TRACE_STEPS
#define TRACE_STEPS 1
#define TRACE_DECAY 0.0f
#endif

struct Value {
    const float *weights;
    float result;
    __device__ void read(int idx) { result+=weights[idx]; }
};
struct Update {
    float *weights, *signed_errors, *abs_errors;
    float error, step;
    __device__ void read(int idx) {
        float coherence=1.f;
        if (signed_errors) {
            float total=atomicAdd(signed_errors+idx,error)+error;
            float absolute=atomicAdd(abs_errors+idx,fabsf(error))+fabsf(error);
            if (absolute>0) coherence=fminf(1.f,fabsf(total)/absolute);
        }
        atomicAdd(weights+idx,step*coherence);
    }
};
__device__ float value(Board after, const float* weights, const float* base, float base_scale) {
    Value op={weights, 0.f};
    features(after,op);
    return op.result + base_scale*(row_value(after,base)+row_value(transpose(after),base));
}
__device__ float evaluate(Board b, Board t, int direction, const int* slides, const int* gains,
                          float* weights, const float* base, float scale, float bonus, bool before_goal,
                          Board &after, int &gain, float &v) {
    after=slide(b,t,direction,slides,gains,gain);
    if (b==after) return __int_as_float(0xff800000);
    v=value(after,weights,base,scale);
    return v+gain+(before_goal && gain>=2048 && peak(after)>=11 ? bonus : 0.f);
}
extern "C" __global__ void action_scores(const Board* boards, int n, const int* slides, const int* gains,
                            float* weights, const float* base, float scale, float bonus, float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Board b=boards[i], t=transpose(b);
    bool before_goal=peak(b)<11;
    for(int a=0;a<4;a++) {
        Board after; int gain; float v;
        out[4*i+a]=evaluate(b,t,a,slides,gains,weights,base,scale,bonus,before_goal,after,gain,v);
    }
}
extern "C" __global__ void episodes(const Board* seeds, int n, int cap, float alpha, float eps,
                       const int* slides, const int* gains, float* weights, const float* base,
                       float scale, float bonus, float clip, float* signed_err, float* abs_err, int* output) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Board mixed=seeds[i]+0x9e3779b97f4a7c15ULL;
    mixed=(mixed^(mixed>>30))*0xbf58476d1ce4e5b9ULL;
    mixed=(mixed^(mixed>>27))*0x94d049bb133111ebULL;
    U32 rng=(U32)(mixed^(mixed>>31)); if(!rng) rng=1;
    Board b=spawn(0,rng); b=spawn(b,rng);
    Board prev=0, history[TRACE_STEPS]={0};
    int score=0, steps=0;
    bool before_goal=true;
    float unit_alpha=alpha/FEATURE_COUNT;
    for (;steps<cap;steps++) {
        Board t=transpose(b), chosen=0;
        float best=-1.e30f;
        int chosen_gain=0, legal=0;
        bool explore=eps>0 && random32(rng)*(1.f/4294967296.f)<eps;
        for (int a=0;a<4;a++) {
            Board after; int gain; float v;
            float q=evaluate(b,t,a,slides,gains,weights,base,scale,bonus,before_goal,after,gain,v);
            if (after==b) continue;
            legal++;
            bool take=explore ? (__umulhi(random32(rng),(U32)legal)==0) : legal==1 || q>best;
            if (take) { best=q; chosen=after; chosen_gain=gain; }
        }
        if(prev) {
            float delta=(legal ? best : 0.f)-value(prev,weights,base,scale);
            delta=fmaxf(-clip,fminf(clip,delta));
            float traced=delta;
            #pragma unroll
            for(int j=0;j<TRACE_STEPS;j++) {
                if(!history[j]) break;
                Update change={weights,signed_err,abs_err,traced,unit_alpha*traced};
                features(history[j],change);
                traced*=TRACE_DECAY;
            }
        }
        if(!legal) break;
        if(chosen_gain>=2048) before_goal=before_goal && peak(chosen)<11;
        score+=chosen_gain;
        prev=chosen;
        #pragma unroll
        for(int j=TRACE_STEPS-1;j>0;j--) history[j]=history[j-1];
        history[0]=chosen;
        b=spawn(chosen,rng);
    }
    // The score cap is a horizon for statistics; bootstrap the last afterstate
    // when truncated instead of treating all states encountered there as losses.
    output[3*i]=score; output[3*i+1]=1 << peak(b); output[3*i+2]=steps;
}

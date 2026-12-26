// Exact prompt-lookup replay at every historical start. The verifier tape is immutable.
// Only verify_hits reads the future. Historical occurrences are found online.
#include "draft.hpp"
using namespace by;
namespace natural {
const int levels=5,profiles=10,largest=33;
const int caps[levels]={1,2,4,8,INT_MAX};
struct Look{
    int source=-1,available=0,hits=0;
};
struct Prefix{
    int anchor=0,base=0;
};
int verify_hits(const int* start,int count,const int* y,int left){
    int h=0;
    while(h<count&&h<left&&start[h]==y[h])++h;
    return h;
}
bool eos(int v){return v==151643||v==151645;}
vector<vector<Look>> proposals(const Sample&s,int N,bool slow){
    int P=s.p;auto x=s.x.data();
    History H(x);
    for(int u=0;u<P;u++)H.feed(u);
    vector<vector<Look>> a(profiles,vector<Look>(N));
    vector<int> last(N+P,-1),streak(N+P);
    for(int u=0;u<N;u++){
        int n=P+u;
        int lengths[levels]={},src[profiles];fill(begin(src),end(src),-1);
        // d is an occurrence offset. If the preceding pair at this offset
        // was tested last time, its exact suffix length grows by one.
        for(int j=H.prev[n-1];j>=0;j=H.prev[j]){
            int d=n-1-j,common=1;
            if(last[d]==n-1)common=streak[d]+1;
            else if(u==0)while(j>=common&&x[j-common]==x[n-1-common])++common;
            last[d]=n;streak[d]=common;
            for(int c=0;c<levels;c++){
                int k=min(caps[c],common);
                if(k>=lengths[c]){
                    src[2*c]=j+1;
                    if(k>lengths[c])src[2*c+1]=j+1;
                    lengths[c]=k;
                }
            }
        }
        for(int c=0;c<profiles;c++){
            Look&r=a[c][u];r.source=src[c];
            if(slow){
                auto score=H.find(n,caps[c/2],INT_MAX);
                assert(r.source==(c%2?score.recent:score.first));
            }
            if(r.source<0)continue;
            while(r.source+r.available<n&&r.available<largest&&!eos(x[r.source+r.available]))++r.available;
            r.hits=verify_hits(x+r.source,r.available,x+n,N-u);
        }
        H.feed(n);
    }
    return a;
}
struct Record{
    int base=0,wide=0,guard=0,max_gap=0,first_loss=-1,first_max=-1,n_loss=0,repairs=0,max_guard=0;
    int oracle=0,gap_oracle=0,bad_start=0,worst_drop=0;
    long long pos_base=0,pos_wide=0,pos_guard=0;
};
Record score(const Sample&s,const vector<Look>&a,int w,bool control){
    int N=a.size(),big=w+1;
    vector<Prefix> p(N);
    Record r;
    for(int i=0;i<N;){
        int next=min(N,i+1+min(w,a[i].hits));r.base++;
        r.pos_base+=1+min(w,a[i].available);
        for(int t=i;t<next;t++)p[t]={i,r.base};
        i=next;
    }
    int past=0,reach=0;
    for(int i=0;i<N;i++){
        int fresh=min(N,i+1+min(big,a[i].hits));
        if(past>fresh){r.bad_start++;r.worst_drop=max(r.worst_drop,past-fresh);}
        past=max(past,fresh);
        if(i==reach){
            ++r.oracle;
            reach=past;
        }
    }
    for(int i=0;i<N;){
        r.wide++;r.pos_wide+=1+min(big,a[i].available);
        int next=min(N,i+1+min(big,a[i].hits));
        for(;i<next;i++){
            int gap=r.wide-p[i].base;
            assert(r.wide<=1+w*(p[i].base-1));
            if(gap>0){r.n_loss++;if(r.first_loss<0)r.first_loss=i+1;}
            if(gap>r.max_gap){r.max_gap=gap;r.first_max=i+1;}
        }
    }
    // Reference boundaries are an equivalent offline implementation of the
    // shadow counter. At u, p[u] is known from the prefix y[0:u] alone.
    for(int u=0;u<N;){
        int index=p[u].anchor,age=u-index,credit=p[u].base-1-r.guard;
        assert(credit>=0&&age<=w);
        int need=min(w,a[index].available)-age;
        assert(need>=0);
        int n=min(big,a[u].available);
        bool cover=n>=need;
        const int* ptr=s.x.data();
        if(credit==0&&need>0&&cover){
            int src=a[index].source+age;
            cover=equal(ptr+src,ptr+src+need,ptr+a[u].source);
        }
        int match=min(big,a[u].hits);
        if(credit==0&&!cover){
            r.repairs++;n=need;
            match=verify_hits(ptr+a[index].source+age,need,ptr+s.p+u,N-u);
        }
        ++r.guard;r.pos_guard+=1+n;
        int next=min(N,u+1+match);
        for(;u<next;u++)r.max_guard=max(r.max_guard,r.guard-p[u].base);
    }
    assert(r.max_guard==0&&r.guard<=r.base&&r.oracle<=r.wide&&r.oracle<=r.base);
    if(control){
        assert(!r.n_loss&&!r.repairs&&r.wide==r.guard&&r.wide==r.oracle&&r.bad_start==0);
    }
    return r;
}
void print_one(const Sample&s,int n,int v,int w,const Record&r){
    cout<<s.tag<<","<<hex<<s.id<<dec<<","<<s.p<<","<<n<<","<<s.r<<","
      <<(v%2?"recent":"first")<<","<<(v/2==4?0:caps[v/2])<<","<<w<<","<<r.base<<","<<r.wide<<","<<r.guard<<","
      <<r.max_gap<<","<<r.first_loss<<","<<r.first_max<<","<<r.n_loss<<","<<r.repairs<<","<<r.max_guard<<","
      <<r.oracle<<","<<r.bad_start<<","<<r.worst_drop<<","<<r.pos_base<<","<<r.pos_wide<<","<<r.pos_guard<<"\n";
}
void test(){
    mt19937 gen(841619);
    for(int s=0;s<400;s++){
        Sample z;z.tag=0;z.id=s;z.p=1+gen()%68;z.r=1+gen()%118;
        int d=(s%13)+1;
        for(unsigned j=0;j<z.p+z.r;j++)z.x.push_back((j<z.p&&gen()%23==2)?151645:gen()%d);
        auto all=proposals(z,z.r,true);
        for(int v=0;v<profiles;v++)
            for(int w=1;w<=32;w++)score(z,all[v],w,v>=8);
    }
    cerr<<"Exact longest-suffix checks and nested reference bounds: 400 streams x 10 lookups x 32 widths\n";
}
}
int main(int argc,char**argv){
    using namespace natural;
    ios::sync_with_stdio(false);
    if(argc==1){test();return 0;}
    cout<<"task,id,prompt,tokens,original,tie,cap,w,base,wide,guard,gap,loss_at,peak_at,affected,repairs,guard_gap,oracle,unstable,drop,base_pos,wide_pos,guard_pos\n";
    ifstream f(argv[1],ios::binary);
    if(!f)throw runtime_error("no stream");
    Sample s;int count=0;long long total=0;
    while(s.read(f)){
        int N=s.r;
        for(int j=0;j<N;j++)if(eos(s.x[s.p+j]))N=j+1;
        // An optional hint for the independent checker limits input count only.
        if(argc>2&&count>=stoi(argv[2]))break;
        auto a=proposals(s,N,false);
        for(int w:{4,10,16,32})for(int v=0;v<profiles;v++){
            auto r=score(s,a[v],w,v>=8);
            print_one(s,N,v,w,r);
        }
        ++count;total+=N;
        if(count%500==0)cerr<<"progress "<<count<<" "<<total<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<"\n";
    }
    cerr<<"complete "<<count<<" "<<total<<" cpu "<<clock()/double(CLOCKS_PER_SEC)<<"\n";
}

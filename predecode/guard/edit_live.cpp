// Online chain proposals for the experiment in 98.md. No reference answer is passed.
#include "draft.hpp"
#include "edit_route.hpp"
using namespace std;
namespace ec {
using edit::Trace;
using edit::Book;
struct Session{
    int kind;
    int brief=0,forced=0;
    vector<int> words;
    unique_ptr<edit::Source> src;
    unique_ptr<Trace> state;
    Session(int method,const Book&book,const int *p,int n):kind(method),words(p,p+n){
        if(kind>=3){
            src.reset(new edit::Source(p,n));
            state.reset(new Trace(*src,&book));
        }
    }
    int original()const{return kind<3?int(words.size())-seen:src->n;}
    int seen=0;
    int suffix(int*out,int limit)const{
        int origin=0,n=words.size();
        if(seen){
            int best=0;origin=n;
            for(int j=0;j+1<n;++j)if(words[j]==words.back()){
                int d=1;
                while(d<=j&&(kind!=2||d<8)&&words[j-d]==words[n-1-d])++d;
                if(d>best||(d==best&&kind==1))best=d,origin=j+1;
            }
        }
        int count=min(limit,n-origin);
        copy_n(words.data()+origin,count,out);
        return count;
    }
    int propose(int*out,int limit){
        if(kind<3)return suffix(out,limit);
        int mode=kind==3?2:kind==6?-1:4;
        if(kind==5&&!state->credit(brief))mode=-1,forced++;
        if(kind==3){
            // Context alone, so there is no need to evaluate the edit automata.
            auto&x=*state;
            int n=0;
            while(n<limit){
                edit::Features g{};
                g.start=x.y.empty();
                x.matches(src->x,g.src);x.matches(x.y,g.local);
                g.gram=x.b->lookup(x.y);
                int a=edit::head(*src,g,2);
                if(a<0)break;
                out[n++]=a;x.y.push_back(a);
            }
            x.y.resize(seen);return n;
        }
        Trace copy=*state;
        for(int i=0;i<limit;++i){
            auto info=copy.assess();
            int a=edit::head(*src,info,mode);
            if(a<0)return i;
            out[i]=a;
            if(i+1<limit)copy.feed(a,info);
        }
        return limit;
    }
    void commit(const int*p,int n,bool incomplete){
        if(kind<3)words.insert(words.end(),p,p+n);
        else if(kind==3)state->y.insert(state->y.end(),p,p+n);
        else for(int i=0;i<n;++i){
            auto g=state->assess();
            state->feed(p[i],g);
        }
        seen+=n;
        brief+=incomplete;
    }
};
}
extern "C" {
edit::Book* readbook(const char*path){
    auto b=make_unique<edit::Book>();
    for(auto leaf:{"cie-dev.bin","hef-dev.bin"}){
        ifstream in(string(path)+"/"+leaf,ios::binary);
        if(!in)return nullptr;
        by::Sample r;
        while(r.read(in))b->train(r.x.data()+r.p,r.r);
    }
    if(b->texts!=5680||b->steps!=850862)return nullptr;
    b->freeze();
    return b.release();
}
void releasebook(edit::Book*b){delete b;}
ec::Session* begin_session(int kind,const edit::Book*b,const int*x,int n){
    return new ec::Session(kind,*b,x,n);
}
int propose(ec::Session*h,int*out,int limit){return h->propose(out,limit);}
void commit_words(ec::Session*h,const int*p,int n,int brief){h->commit(p,n,brief);}
int finish(ec::Session*h){int forced=h->forced;delete h;return forced;}
}

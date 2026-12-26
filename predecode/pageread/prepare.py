"""BX: measure an image-only reader using labelled price boxes on downsampled full pages."""
from pageread.source import *
from PIL import Image,ImageOps
import io,time,json
C=V.CACHE
SCALES=(192,128,256,144,160,176,208,224,240,272,320,384,-192)
H,W=12,56
def uid(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()[:16]
def group(r):
    ident=re.sub(r'\W','',''.join(r['entities'].get('company') or '').upper())
    return uid(ident or r['key'])
def doc(r):return uid('vgrid01/'+r['key'])
def ids(r):
    # The recogniser is given a type and boxes. Neither the number nor label length is passed to the reader.
    w,h=r['image_size']['width'],r['image_size']['height']
    for k,(label,b) in enumerate(zip(r['words'],r['bboxes'])):
        q=label.strip()
        if not V.amount(q):continue
        x,y,X,Y=b
        if not 0<=x<X<=w or not 0<=y<Y<=h:continue
        yield k,b,V.digits(q)
def down(original,w):
    view=original.resize((abs(w),max(1,round(original.height*abs(w)/original.width))),Image.Resampling.LANCZOS)
    if w<0:
        buff=io.BytesIO()
        view.save(buff,'JPEG',quality=65)
        view=Image.open(io.BytesIO(buff.getvalue())).copy()
    return view
def window(im,s,b,pad=(0,0)):
    sx,sy=im.width/s[0],im.height/s[1];x,y,X,Y=b
    # Round all corners before the crop. No fractions from high resolution remain.
    x=round(x*sx);y=round(y*sy)
    X=max(x+1,round(X*sx));Y=max(y+1,round(Y*sy))
    return im.crop((max(x-pad[0],0),max(y-pad[1],0),min(X+pad[0],im.width),min(Y+pad[1],im.height)))
def raster(crop):
    h,w=crop.height,crop.width
    size=min(W,max(1,round(w*H/max(1,h))))
    q=np.full((H,W),255,dtype='uint8')
    if h and w:q[:,:size]=np.asarray(crop.resize((size,H),Image.Resampling.BILINEAR))
    return q
def make(split):
    p=get(split);rows=meta(p);t=time.monotonic()
    scales=SCALES if split=='train' else SCALES[:3]+(-192,)
    n=sum(len(list(ids(r))) for r in rows)
    view=np.zeros((n,len(scales),H,W),dtype='uint8');box=np.zeros((n,len(scales),2),dtype='i2')
    book=[];index=0
    for g in range(p.num_row_groups):
        imgs=p.read_row_group(g,columns=['image'],use_threads=False)['image']
        for k,r in enumerate(rows[index:index+len(imgs)]):
            crops=list(ids(r))
            if not crops:continue
            merchant=group(r);d=doc(r)
            part='test' if split=='test' else ('dev' if int(uid('BX,1/'+merchant),16)%5==0 else 'fit')
            with Image.open(io.BytesIO(imgs[k].as_py()['bytes'])) as z:
                orig=z.convert('L')
            s=orig.size
            assert s==(r['image_size']['width'],r['image_size']['height'])
            a=len(book)
            for i,b,q in crops:book.append((d,merchant,i,q,part))
            for j,width in enumerate(scales):
                page=down(orig,width)
                for pos,(_,b,_) in enumerate(crops,a):
                    cropped=window(page,s,b)
                    view[pos,j]=raster(cropped)
                    box[pos,j]=cropped.size
        index+=len(imgs)
        del imgs
        print(index,len(book),round(time.monotonic()-t,1),flush=True)
    assert len(book)==n
    books=np.array(book)
    assert not (set(books[books[:,4]=='fit',1])&set(books[books[:,4]=='dev',1]))
    for part in sorted(set(books[:,4])):
        m=books[:,4]==part
        print(part,int(m.sum()),'pages',len(set(books[m,0])),'merchants',len(set(books[m,1])),
             'pixel sha',hashlib.sha256(view[m].tobytes()).hexdigest(),flush=True)
        np.savez(C/('bx-'+part+'.npz'),doc=books[m,0],group=books[m,1],id=books[m,2].astype(int),
                 target=books[m,3],im=view[m],scale=scales,geometry=box[m])
if __name__=='__main__':make(sys.argv[1])

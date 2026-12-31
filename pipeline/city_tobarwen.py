"""Number and key Andrew's Tobarwen drawing. The artwork itself is not altered."""
import sys
from PIL import Image,ImageDraw,ImageFont
src,fonts,out=sys.argv[1:4]
K=2
art=Image.open(src).convert('RGB'); W,H=art.width*K,art.height*K
art=art.resize((W,H),Image.LANCZOS)
f=lambda n,s,w=None:(lambda q:(w and q.set_variation_by_axes([w]),q)[1])(ImageFont.truetype(f'{fonts}/{n}',s))
cinzel=lambda s,w=600:f('Cinzel[wght].ttf',s,w)
garamond=lambda s,w=500:f('EBGaramond[wght].ttf',s,w)
ital=lambda s,w=500:f('EBGaramond-Italic[wght].ttf',s,w)
SITES=[('Elsverdrassil','the World Tree',118,78),('Céadlys','the Court of the First',232,196),
('Dalenwydd','the Library of Leaves',592,300),('Pant-y-Gân','the Hollow of the Song',1190,500),
('Hunfa','the Place of Sleep',975,52),('Llwyn y Cyfeillion','the Grove of Friends',1146,792)]
PAPER,INK,RED=(238,229,207),(43,29,20),(122,31,31)
M=560; im=Image.new('RGB',(W,H+M),PAPER); im.paste(art,(0,0)); d=ImageDraw.Draw(im)
def badge(x,y,n,r):
    d.ellipse((x-r-5,y-r-5,x+r+5,y+r+5),fill=PAPER); d.ellipse((x-r,y-r,x+r,y+r),fill=RED)
    d.text((x,y+1),str(n),font=cinzel(int(r*1.25),700),fill=(250,243,226),anchor='mm')
for i,(a,b,x,y) in enumerate(SITES,1): badge(x*K,y*K,i,34)
d.line((0,H+3,W,H+3),fill=INK,width=8); d.rectangle((26,H+34,W-26,H+M-26),outline=RED,width=4)
d.text((110,H+200),'TOBARWEN',font=cinzel(118),fill=RED,anchor='lm')
d.text((114,H+318),'the White Spring',font=ital(76),fill=INK,anchor='lm')
for i,(a,b,_,_) in enumerate(SITES):
    x=920+(i//3)*985; y=H+135+(i%3)*145
    badge(x,y,i+1,38); d.text((x+68,y-4),a,font=garamond(70,650),fill=INK,anchor='lm')
    w=d.textlength(a,font=garamond(70,650)); d.text((x+68+w+22,y-2),b,font=ital(50),fill=(96,72,54),anchor='lm')
im.save(out,quality=80,optimize=True,progressive=True); print(im.size)

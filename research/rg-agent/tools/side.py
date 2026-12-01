import sys
from PIL import Image,ImageDraw
# pair.py out.jpg label1=img1 label2=img2 ...  (all scaled to height H)
out=sys.argv[1]; H=int(360)
ims=[]
for a in sys.argv[2:]:
    lab,p=a.split('=',1); im=Image.open(p).convert('RGB'); w=int(im.width*H/im.height); ims.append((lab,im.resize((w,H))))
W=sum(i.width for _,i in ims)+6*(len(ims)-1)
sheet=Image.new('RGB',(W,H+18),(20,20,20));d=ImageDraw.Draw(sheet);x=0
for lab,im in ims:
    sheet.paste(im,(x,18));d.text((x+2,3),lab,fill=(230,230,230));x+=im.width+6
sheet.save(out,quality=88)

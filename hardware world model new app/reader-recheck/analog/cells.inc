* ICsprout55 core devices. PMOS/NMOS geometry 720/360 nm unless noted.
.subckt inv a y v mult=1
Xn y a 0 0 nm1p2_svt_lp w=360n l=60n mr=mult
Xp y a v v pm1p2_svt_lp w=720n l=60n mr=mult
.ends inv

* Parallel inverter chains give opposite final gate polarities.
.subckt driver a out v vio up=18 down=12 drive=4 rs=12
X1 a x v inv
X2 x y v inv mult=2
X3 y lo v inv mult=drive
X4 a z v inv mult=2
X5 z hi v inv mult=drive
Xpu vio hi d 0 nm1p2_svt_lp w=360n l=60n mr=up
Xpd d lo 0 0 nm1p2_svt_lp w=360n l=60n mr=down
Rsrc d out {rs}
.ends driver

* Differential PMOS input, falling-edge evaluation, NMOS reset.
* For pad > ref the right arm "s" wins. The other arm discharges.
.subckt sense pad ref ck q v
Xt t ck v v pm1p2_svt_lp w=720n l=60n mr=4
Xa a pad t v pm1p2_svt_lp w=720n l=60n mr=3
Xb b ref t v pm1p2_svt_lp w=720n l=60n mr=3
Xpr r s a v pm1p2_svt_lp w=720n l=60n mr=2
Xps s r b v pm1p2_svt_lp w=720n l=60n mr=2
Xnr r s 0 0 nm1p2_svt_lp w=360n l=60n mr=2
Xns s r 0 0 nm1p2_svt_lp w=360n l=60n mr=2
Xca a ck 0 0 nm1p2_svt_lp w=360n l=60n
Xcb b ck 0 0 nm1p2_svt_lp w=360n l=60n
Xcr r ck 0 0 nm1p2_svt_lp w=360n l=60n
Xcs s ck 0 0 nm1p2_svt_lp w=360n l=60n
* Cross-coupled NOR gates keep the decision after reset.
Xqb s h hb v nor
Xq r hb h v nor
* Isolate SR latch from external load.
Xbuf hb q v inv mult=2
.ends sense

.subckt nor a b y v
Xpa z a v v pm1p2_svt_lp w=720n l=60n mr=2
Xpb y b z v pm1p2_svt_lp w=720n l=60n mr=2
Xna y a 0 0 nm1p2_svt_lp w=360n l=60n
Xnb y b 0 0 nm1p2_svt_lp w=360n l=60n
.ends nor

* Optional parallel-to-DDR TX. Held odd path is transparent while even is active.
.subckt tg a y en enb v
Xn a en y 0 nm1p2_svt_lp w=360n l=60n
Xp a enb y v pm1p2_svt_lp w=720n l=60n
.ends tg

.subckt serialize ea ob en enb z v
Xpa ea eneg v inv
Xpb eneg a v inv mult=2
Xpc ob oneg v inv
Xpd oneg b v inv mult=2
Xcapture b x en enb v tg
Xhold1 x t v inv
Xhold2 t h v inv
Xfeedback h x enb en v tg
Xeven a m en enb v tg
Xodd h m enb en v tg
Xi1 m d v inv
Xi2 d z v inv mult=2
.ends serialize

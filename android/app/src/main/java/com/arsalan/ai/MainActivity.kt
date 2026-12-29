// ARSALAN PLUS 3 — offline-first local analysis; Railway AI is an optional higher-priority source.
package com.arsalan.ai
import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.widget.*
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

class MainActivity: Activity() {
 private val pool=Executors.newSingleThreadExecutor()
 private val assets=listOf("BTCUSDT","DOGEUSDT","ZECUSDT","PEPEUSDT")
 private val frames=listOf("5m","15m","1h","4h","1d","1w")
 private var asset="BTCUSDT"; private var tf="1h"; private var candles=listOf<Double>()
 private var local="WAIT"; private var decision="WAIT"; private var price=0.0; private var score=0
 private var ai=false; private var source="در انتظار داده"
 private lateinit var root:LinearLayout; private lateinit var priceText:TextView; private lateinit var signalText:TextView
 private lateinit var lamp:TextView; private lateinit var status:TextView; private lateinit var info:TextView
 private lateinit var market:TextView; private lateinit var chart:Chart
 private val prefs by lazy{getSharedPreferences("arsalan3",MODE_PRIVATE)}
 override fun onCreate(savedInstanceState:Bundle?){super.onCreate(savedInstanceState)
  window.statusBarColor=0xFF080E19.toInt();window.navigationBarColor=0xFF080E19.toInt()
  val sc=ScrollView(this).apply{setBackgroundColor(0xFF080E19.toInt())}
  root=LinearLayout(this).apply{orientation=1;setPadding(16,16,16,24)};sc.addView(root)
  root.addView(label("ارسلان پلاس ۳",25,Color.WHITE,true))
  root.addView(label("موتور محلی مستقل | هوش مصنوعی ابری اختیاری",12,0xFF9AAAC0.toInt()))
  val bar=LinearLayout(this).apply{orientation=0;gravity=Gravity.CENTER_VERTICAL}
  lamp=label("●",22,0xFF2196F3.toInt(),true);status=label("موتور محلی فعال",13,Color.WHITE,true)
  bar.addView(lamp);bar.addView(status);market=label("   بازار: در انتظار",12,0xFFFFC857.toInt());bar.addView(market);root.addView(panel(bar))
  root.addView(label("دارایی",13,0xFFB8C6D9.toInt(),true))
  val ar=LinearLayout(this).apply{orientation=0}
  listOf("BTC","DOGE","ZEC","PEPE").forEachIndexed{i,n->ar.addView(chip(n){asset=assets[i];refresh()})};root.addView(ar)
  root.addView(label("تایم‌فریم",13,0xFFB8C6D9.toInt(),true))
  val fr=LinearLayout(this).apply{orientation=0};frames.forEach{f->fr.addView(chip(f){tf=f;refresh()})};root.addView(fr)
  root.addView(panel(LinearLayout(this).apply{orientation=1;addView(label("قیمت فعلی",13,0xFF9AAAC0.toInt()));priceText=label("—",26,Color.WHITE,true);addView(priceText)}))
  root.addView(panel(LinearLayout(this).apply{orientation=1;addView(label("تصمیم موتور",13,0xFF9AAAC0.toInt()));signalText=label("در انتظار داده",24,0xFFFFC857.toInt(),true);addView(signalText);info=label("تحلیل محلی روی گوشی اجرا می‌شود.",12,0xFFB8C6D9.toInt());addView(info)}))
  chart=Chart();root.addView(panel(chart,210))
  val buttons=LinearLayout(this).apply{orientation=0}
  buttons.addView(Button(this).apply{text="به‌روزرسانی";setOnClickListener{refresh()};layoutParams=LinearLayout.LayoutParams(0,-2,1f)})
  buttons.addView(Button(this).apply{text="اولویت محلی";setOnClickListener{useLocal();render()};layoutParams=LinearLayout.LayoutParams(0,-2,1f)})
  root.addView(buttons)
  root.addView(label("چراغ آبی: موتور محلی | چراغ سبز: هوش مصنوعی فعال و دارای اولویت. قطع Railway اجرای اپ را متوقف نمی‌کند.",11,0xFF8FA3BD.toInt()))
  setContentView(sc);restore();refresh()
 }
 private fun refresh(){render();pool.execute{try{
  val rows=JSONArray(get("https://api.binance.com/api/v3/klines?symbol="+asset+"&interval="+tf+"&limit=250"))
  val v=(0 until rows.length()).mapNotNull{rows.getJSONArray(it).optString(4).toDoubleOrNull()}.filter{it>0}
  if(v.size<40)error("کندل کافی نیست")
  candles=v;price=v.last();calculate();source="Binance"
  prefs.edit().putString("c_"+asset,JSONArray(v).toString()).putString("last",asset).apply()
  runOnUiThread{useLocal();render()};tryAI()
 }catch(e:Exception){
  try{val a=JSONArray(prefs.getString("c_"+asset,"[]"));val v=(0 until a.length()).map{a.optDouble(it)}.filter{it>0}
   if(v.size<30)throw Exception();candles=v;price=v.last();calculate();source="حافظه گوشی";runOnUiThread{useLocal();render()}
  }catch(_:Exception){runOnUiThread{price=0.0;candles=emptyList();source="بدون داده";useLocal();decision="WAIT";render();info.text="داده معتبر موجود نیست؛ موتور محلی سیگنال ساختگی تولید نمی‌کند."}}
 }}}
 private fun tryAI(){try{
  val sym=asset.removeSuffix("USDT")
  val o=JSONObject(get("https://arslan-server-production.up.railway.app/v1/analysis/"+sym+"?timeframe="+tf))
  val s=(o.optJSONObject("decision")?:JSONObject()).optString("signal","WAIT").uppercase()
  if(s=="LONG"||s=="SHORT"||s=="WAIT")runOnUiThread{ai=true;decision=s;lamp.setTextColor(0xFF20C878.toInt());status.text="هوش مصنوعی فعال — اولویت AI";status.setTextColor(0xFF20C878.toInt());render()}
 }catch(_:Exception){runOnUiThread{useLocal();render()}}}
 private fun calculate(){val e9=ema(candles,9);val e21=ema(candles,21);val e50=ema(candles,50);val r=rsi(candles,14)
  val m=series(candles,12).zip(series(candles,26)){a,b->a-b};val ml=m.last();val ms=ema(m,9)
  score=(if(e9>e21)1 else -1)+(if(e21>e50)1 else -1)+(if(r>=52)1 else if(r<=48)-1 else 0)+(if(ml>ms)1 else -1)
  local=if(score>=2)"LONG" else if(score<=-2)"SHORT" else "WAIT"
 }
 private fun useLocal(){ai=false;decision=local;lamp.setTextColor(0xFF2196F3.toInt());status.text="موتور محلی فعال";status.setTextColor(Color.WHITE)}
 private fun render(){if(!::priceText.isInitialized)return
  priceText.text=if(price>0)String.format("%,.6f USDT",price) else "—";priceText.textDirection=View.TEXT_DIRECTION_LTR
  signalText.text=when(decision){"LONG"->"خرید ▲";"SHORT"->"فروش ▼";else->"انتظار"}
  signalText.setTextColor(if(ai)0xFF20C878.toInt() else if(decision=="LONG")0xFF20C878.toInt() else if(decision=="SHORT")0xFFFF6B7A.toInt() else 0xFFFFC857.toInt())
  info.text="سیگنال: "+decision+" | امتیاز محلی: "+score+"/4 | منبع: "+source+if(ai)"\nهوش مصنوعی بر موتور محلی اولویت دارد." else "\nتحلیل EMA، RSI و MACD روی گوشی اجرا شده است."
  market.text="   بازار: "+source;chart.data=candles;chart.invalidate()
 }
 private fun restore(){asset=prefs.getString("last",asset)?:asset;try{val a=JSONArray(prefs.getString("c_"+asset,"[]"));candles=(0 until a.length()).map{a.optDouble(it)}.filter{it>0};if(candles.size>=30){price=candles.last();calculate();source="حافظه گوشی";useLocal();render()}}catch(_:Exception){}}
 private fun get(u:String):String{val c=URL(u).openConnection() as HttpURLConnection;c.connectTimeout=7000;c.readTimeout=9000
  try{if(c.responseCode !in 200..299)throw Exception("HTTP "+c.responseCode);return c.inputStream.bufferedReader().use{it.readText()}}finally{c.disconnect()}}
 private fun ema(v:List<Double>,p:Int):Double{if(v.isEmpty())return 0.0;val k=2.0/(p+1);var e=v.take(min(p,v.size)).average();for(x in v.drop(min(p,v.size)))e=x*k+e*(1-k);return e}
 private fun series(v:List<Double>,p:Int):List<Double>{val k=2.0/(p+1);var e=v.first();return v.mapIndexed{i,x->if(i==0)e=x else e=x*k+e*(1-k);e}}
 private fun rsi(v:List<Double>,p:Int):Double{val d=v.zipWithNext{a,b->b-a}.takeLast(p);val g=d.filter{it>0}.sum()/p;val l=-d.filter{it<0}.sum()/p;if(l==0.0)return 100.0;return 100-100/(1+g/l)}
 private fun label(s:String,z:Int,c:Int,b:Boolean=false)=TextView(this).apply{text=s;textSize=z.toFloat();setTextColor(c);if(b)setTypeface(typeface,1);setPadding(4,7,4,7)}
 private fun panel(v:View,h:Int=-1)=FrameLayout(this).apply{setBackgroundColor(0xFF111D30.toInt());setPadding(12,10,12,10);addView(v,FrameLayout.LayoutParams(-1,if(h>0)h else -2))}
 private fun chip(s:String,act:()->Unit)=TextView(this).apply{text=s;textSize=12f;gravity=Gravity.CENTER;setTextColor(Color.WHITE);setPadding(5,9,5,9);setBackgroundColor(0xFF18283D.toInt());layoutParams=LinearLayout.LayoutParams(0,-2,1f).apply{setMargins(2,2,2,2)};setOnClickListener{act()}}
 override fun onDestroy(){pool.shutdownNow();super.onDestroy()}
 inner class Chart:View(this){var data=emptyList<Double>();override fun onDraw(c:android.graphics.Canvas){c.drawColor(0xFF0D1727.toInt());if(data.size<2)return
  val d=data.takeLast(70);val lo=d.minOrNull()?:return;val hi=d.maxOrNull()?:return;val span=max(hi-lo,0.0000001);val pad=18f;val step=(width-2*pad)/d.size;val p=android.graphics.Paint(3)
  for(i in 0..3){val y=pad+(height-2*pad)*i/3f;p.color=0xFF26364C.toInt();c.drawLine(pad,y,width-pad,y,p)}
  d.forEachIndexed{i,v->val x=pad+i*step+step/2;val y=height-pad-((v-lo)/span).toFloat()*(height-2*pad);p.color=if(i==0||v>=d[i-1])0xFF20C878.toInt() else 0xFFFF6B7A.toInt();p.strokeWidth=max(2f,step*.55f);c.drawLine(x,y-5,x,y+5,p)}
 }}
}
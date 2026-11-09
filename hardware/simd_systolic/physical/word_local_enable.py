"""Split integer F2 register banks into words with equivalent local enables."""

HELPER='''  // Each word retains the original register boundary and exact width.
  // Local valid-state copies are checked against the original F2 admission.
  def wordRegister(x:UInt):UInt = {
    require(cfg.stages==2)
    val width=x.getWidth
    require(width>0)
    Cat((0 until (width+31)/32).reverse.map {word=>
      val hi=math.min(width-1,32*word+31)
      RegEnable(x(hi,32*word),localAdvance())
    })
  }
'''


def transform(text):
    if text.count('  def localAdvance():Bool = {')!=1:
        raise ValueError('word enables require the qualified local F2 controller')
    anchor='  val requestWidth=(new Request).getWidth'
    if text.count(anchor)!=1:raise ValueError('unexpected F2 request boundary')
    text=text.replace(anchor,HELPER+anchor,1)
    replacements=[
        ('val pairLeft=RegEnable(partials.io.term0,ce)','val pairLeft=wordRegister(partials.io.term0)'),
        ('val pairRight=RegEnable(partials.io.term1,ce)','val pairRight=wordRegister(partials.io.term1)'),
        ('(RegEnable(a*b,ce),RegEnable(acc,ce),RegEnable(a,ce),RegEnable(b,ce),RegEnable(op,ce))',
         '(RegEnable(a*b,ce),wordRegister(acc.asUInt).asSInt,wordRegister(a.asUInt).asSInt,wordRegister(b.asUInt).asSInt,wordRegister(op))'),
        ('val reg=RegEnable(full.asUInt,ce)','val reg=wordRegister(full.asUInt)')]
    for old,new in replacements:
        if text.count(old)!=1:raise ValueError('unexpected integer register boundary: '+old)
        text=text.replace(old,new,1)
    return text

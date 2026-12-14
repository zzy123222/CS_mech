"""Combine the two parts of Appendix Fig. B.4 (panels a-c and d-g) onto one page."""
from pypdf import PdfReader, PdfWriter, PageObject, Transformation
from PIL import Image

F = 'results/rev1/figures'
TOP, BOT, OUT = f'{F}/FigR1b_condition_specificity_base', f'{F}/FigR2b_selection_mechanism_base', f'{F}/FigB4_base_raw'

top, bot = PdfReader(f'{TOP}.pdf').pages[0], PdfReader(f'{BOT}.pdf').pages[0]
wt, ht = float(top.mediabox.width), float(top.mediabox.height)
wb, hb = float(bot.mediabox.width), float(bot.mediabox.height)
W, H = max(wt, wb), ht + hb
page = PageObject.create_blank_page(width=W, height=H)
page.merge_transformed_page(bot, Transformation().translate((W - wb) / 2, 0))
page.merge_transformed_page(top, Transformation().translate((W - wt) / 2, hb))
w = PdfWriter(); w.add_page(page); w.write(f'{OUT}.pdf')

it, ib = Image.open(f'{TOP}.png').convert('RGB'), Image.open(f'{BOT}.png').convert('RGB')
s = ib.width / wb
it = it.resize((round(wt * s), round(it.height * wt * s / it.width)), Image.LANCZOS)
im = Image.new('RGB', (max(it.width, ib.width), it.height + ib.height), 'white')
im.paste(it, ((im.width - it.width) // 2, 0)); im.paste(ib, ((im.width - ib.width) // 2, it.height))
im.save(f'{OUT}.png', dpi=Image.open(f'{BOT}.png').info.get('dpi', (600, 600)))
print('saved', OUT, round(W), 'x', round(H), 'pt;', im.size, 'px')

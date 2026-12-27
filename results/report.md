# گزارش آزمایش‌های ShapeMatch 2D

مجموعه‌ی مرجع: 126 تصویر مصنوعی، 7 کلاس.
تنظیم اصلی: ویژگی `combined`، فاصله‌ی `euclidean`.

## بازیابی (leave-one-out)

Precision و Recall در K=5 و mAP روی کل رتبه‌بندی است. در relevance از نوع class هر query
۱۷ نمونه‌ی مرتبط دارد، پس حداکثر Recall@5 برابر 0.294 است.

| features | metric | relevance | P@5 | R@5 | mAP |
|---|---|---|---|---|---|
| combined | euclidean | class | 0.995 | 0.293 | 0.985 |
| combined | euclidean | instance | 0.440 | 0.440 | 0.529 |
| combined | manhattan | class | 0.997 | 0.293 | 0.992 |
| combined | manhattan | instance | 0.425 | 0.425 | 0.529 |
| hu | euclidean | class | 0.992 | 0.292 | 0.979 |
| hu | euclidean | instance | 0.470 | 0.470 | 0.576 |
| hu | manhattan | class | 0.992 | 0.292 | 0.991 |
| hu | manhattan | instance | 0.467 | 0.467 | 0.574 |
| geometric | euclidean | class | 0.997 | 0.293 | 0.980 |
| geometric | euclidean | instance | 0.395 | 0.395 | 0.473 |
| geometric | manhattan | class | 1.000 | 0.294 | 0.983 |
| geometric | manhattan | instance | 0.392 | 0.392 | 0.476 |
| combined_raw | euclidean | class | 0.746 | 0.219 | 0.601 |
| combined_raw | euclidean | instance | 0.340 | 0.340 | 0.417 |
| combined_raw | manhattan | class | 0.883 | 0.260 | 0.717 |
| combined_raw | manhattan | instance | 0.441 | 0.441 | 0.485 |

## مقاومت (Precision@5 بر اساس کلاس)

۲۱ تصویر اصلی با یک تغییر کنترل‌شده query شده‌اند (seed=42) و تصویر مبدأ حذف شده است.

| condition | P@5 |
|---|---|
| original | 1.000 |
| rotation | 1.000 |
| scaling | 1.000 |
| translation | 1.000 |
| noise | 1.000 |
| boundary | 1.000 |

## طبقه‌بند KNN عضو ۵ روی تصاویر عضو ۶

| class | accuracy | predictions |
|---|---|---|
| circle | 1.000 | circle: 18 |
| ellipse | 1.000 | ellipse: 18 |
| polygon | در آموزش نیست | pentagon: 18 |
| rectangle | در آموزش نیست | ellipse: 12, circle: 6 |
| square | 0.889 | square: 16, pentagon: 1, circle: 1 |
| star | 1.000 | star: 18 |
| triangle | 1.000 | triangle: 18 |

## زمان اجرا

میانگین هر query (خواندن تصویر تا رتبه‌بندی): 6.81 ms. به سخت‌افزار وابسته است.

## محدودیت‌ها

- داده فقط مصنوعی است و هر کلاس فقط ۳ شکل مبدأ دارد.
- ممان‌های بالاتر Hu در شکل‌های متقارن نزدیک صفرند؛ برای رتبه‌بندی، مقدارهای کوچک‌تر از
  1e-06 مهار می‌شوند. سطرهای `combined_raw` نتیجه‌ی بدون این کار را نشان می‌دهند.
- در relevance از نوع instance عدد پایین است، چون سه شکل مبدأ هر کلاس (مثلاً سه دایره) فقط در
  اندازه فرق دارند و ویژگی‌های مستقل از مقیاس نباید آن‌ها را از هم جدا کنند.
- hu_7 با بازتاب آینه‌ای تغییر علامت می‌دهد؛ درباره‌ی آینه‌ها تصمیمی گرفته نشده است.

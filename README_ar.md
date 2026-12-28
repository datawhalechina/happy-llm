<div align='center'>
    <img src="./images/head.jpg" alt="Happy-LLM" width="100%">
    <h1>Happy-LLM</h1>
</div>

<div align="center">
  <img src="https://img.shields.io/github/stars/datawhalechina/happy-llm?style=flat&logo=github" alt="عدد النجوم على GitHub"/>
  <img src="https://img.shields.io/github/forks/datawhalechina/happy-llm?style=flat&logo=github" alt="عدد نُسخ المستودع على GitHub"/>
  <img src="https://img.shields.io/badge/languages-6-brightgreen?style=flat" alt="ست لغات"/>
  <a href="https://github.com/datawhalechina/happy-llm"><img src="https://img.shields.io/badge/GitHub-Project-blue?style=flat&logo=github" alt="المشروع على GitHub"></a>
  <a href="https://swanlab.cn/@kmno4/Happy-LLM/overview"><img src="https://raw.githubusercontent.com/SwanHubX/assets/main/badge1.svg" alt="SwanLab"></a>
</div>

<div align="center">
  <a href="https://trendshift.io/repositories/14175" target="_blank"><img src="https://trendshift.io/api/badge/repositories/14175" alt="datawhalechina%2Fhappy-llm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</div>

<div align="center" dir="ltr">

[English](./README.md) · [简体中文](./README_zh.md) · [日本語](./README_ja.md) · **[العربية](./README_ar.md)** · [Français](./README_fr.md) · [Deutsch](./README_de.md)

</div>

<div dir="rtl" lang="ar">

<div align="center">
  <h3>ابنِ نموذجًا لغويًا كبيرًا من الصفر</h3>

[اقرأ على الويب](https://datawhalechina.github.io/happy-llm/#/ar) · [دليل الدراسة وإعداد البيئة](https://datawhalechina.github.io/happy-llm/#/ar/setup) · [معاينة الموقع محليًا](./website/README.md)

</div>

## 🎯 عن الدورة

تقدّم Datawhale دورة **Happy-LLM** العملية مجانًا. ستتتبّع كيف يعالج النموذج نصًا، من تقسيمه إلى رموز حتى توليد التنبؤات. وستبني محوّلًا باستخدام PyTorch وتدرّب نموذجًا لغويًا يضمّ 215 مليون مُعامل. وتتناول الفصول الأخيرة استرجاع المعلومات واستخدام الأدوات والتعلّم المعزّز للوكلاء.

بدأت الدورة بأسئلة طرحها قرّاء [self-llm](https://github.com/datawhalechina/self-llm). بعد أن تعلّمت تشغيل نموذج، كيف تبني نموذجًا بنفسك؟ ماذا يحدث أثناء التدريب المسبق؟ وما الذي يتغيّر عند الضبط الدقيق؟

> هذه النسخة العربية مسوّدة ترجمة عن [الأصل الصيني](./README_zh.md). ما زالت بعض الرسوم والتعليقات في الشيفرة والأمثلة باللغة الصينية. يجمع موقع القراءة بين [الفصول العربية](./website/content/ar/) وأمثلة الشيفرة المشتركة بين اللغات من [الملفات الأصلية](./docs/).

## 📖 الفصول

| القراءة على الويب | ما ستتعلّمه | المواد |
| --- | --- | --- |
| [تقديم](https://datawhalechina.github.io/happy-llm/#/ar/preface) | كيف بدأ المشروع ولمن أُعدّت الدورة | [ملف الفصل](./website/content/ar/preface.md) |
| [دليل الدراسة وإعداد البيئة](https://datawhalechina.github.io/happy-llm/#/ar/setup) | اختيار العتاد وإعداد بيئة Python لكل فصل | [ملف الدليل](./website/content/ar/setup.md) |
| [1. أساسيات معالجة اللغة الطبيعية](https://datawhalechina.github.io/happy-llm/#/ar/chapter1) | تقسيم النصوص إلى رموز وتصنيف المستندات وتمثيل الكلمات بمتجهات | [ملف الفصل](./website/content/ar/chapter1.md) |
| [2. معمارية المحوّل](https://datawhalechina.github.io/happy-llm/#/ar/chapter2) | برمجة آلية الانتباه والمُرمِّز ومفكِّك الترميز | [الشيفرة](./docs/chapter2/code/) |
| [3. النماذج اللغوية المدرّبة مسبقًا](https://datawhalechina.github.io/happy-llm/#/ar/chapter3) | مقارنة النماذج التي تستخدم المُرمِّز وحده أو مفكِّك الترميز وحده أو كليهما معًا | [ملف الفصل](./website/content/ar/chapter3.md) |
| [4. النماذج اللغوية الكبيرة](https://datawhalechina.github.io/happy-llm/#/ar/chapter4) | استكشاف أثر حجم النموذج والقدرات الناشئة ومراحل التدريب | [ملف الفصل](./website/content/ar/chapter4.md) |
| [5. بناء نموذجك اللغوي الأول](https://datawhalechina.github.io/happy-llm/#/ar/chapter5) | تدريب أداة ترميز وبناء نموذج صغير يستند إلى معمارية Llama 2 | [الشيفرة](./docs/chapter5/code/) |
| [6. تدريب النماذج عمليًا](https://datawhalechina.github.io/happy-llm/#/ar/chapter6) | إجراء التدريب المسبق والضبط الدقيق باستخدام Transformers وLoRA وQLoRA | [الشيفرة](./docs/chapter6/code/) |
| [7. تطبيقات النماذج اللغوية](https://datawhalechina.github.io/happy-llm/#/ar/chapter7) | تقييم النماذج وبناء نظام للتوليد المعزّز بالاسترجاع وتمكين وكيل من استخدام الأدوات | [RAG](./docs/chapter7/RAG/) · [الوكيل](./docs/chapter7/Agent/) |
| 💡 [8. التعلّم المعزّز للنماذج اللغوية](https://datawhalechina.github.io/happy-llm/#/ar/chapter8) | تطبيق GRPO وOPD وSearch-R1 وReTool | [الشيفرة](./docs/chapter8/) |

في الفصل السادس، ابدأ بـ[دليل التمارين](https://datawhalechina.github.io/happy-llm/#/ar/practice)، ثم انتقل إلى [ملحق المواءمة مع التفضيلات البشرية](https://datawhalechina.github.io/happy-llm/#/ar/alignment). وبعد الفصل الثامن، ستجد مزيدًا من تجارب تدريب الوكلاء في [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 💡 كيف تدرس هذه الدورة؟

ستفيدك بعض الخبرة في Python. تتناول الفصول من الأول إلى الرابع الأساسيات. إذا كانت آلية الانتباه جديدة عليك، فتتبّع تغيّر أبعاد الموترات في الفصل الثاني قبل الانتقال إلى شيفرة التدريب.

في الفصول من الخامس إلى الثامن، افتح الأمثلة بجانب النص وأنت تقرأ. تختلف المكتبات المطلوبة من فصل إلى آخر، لذا استخدم بيئة Python منفصلة لكل فصل. إذا كانت مواردك الحاسوبية محدودة، فابدأ بالنموذج الصغير في الفصل الخامس. وفي الفصل السادس، جرّب خطوات معالجة البيانات على عيّنة صغيرة قبل بدء التدريب.

يوفّر الاتحاد الصيني للحاسوب (CCF) بالتعاون مع Datawhale وGitLink [مواد دراسية ومعلومات عن كيفية الحصول على موارد حاسوبية](https://mp.weixin.qq.com/s/P03f3e2vUUh7OxDP40Ra6w) باللغة الصينية. يمكنك أيضًا زيارة [صفحة المشروع على GitLink](https://gitlink.org.cn/datawhalechina/happy-llm).

## 📦 النماذج والمواد التعليمية

| نقاط التحقق من الفصل الخامس | التنزيل |
| --- | --- |
| Happy-LLM-Chapter5-Base-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-base) |
| Happy-LLM-Chapter5-SFT-215M | [ModelScope](https://www.modelscope.cn/models/kmno4zx/happy-llm-215M-sft) |

- جرّب النموذج بعد الضبط الدقيق في [ModelScope Studio](https://www.modelscope.cn/studios/kmno4zx/happy_llm_215M_sft).
- نزّل [النسخة الصينية المجانية بصيغة PDF، المنقّحة في 2026-12-15](https://github.com/datawhalechina/happy-llm/releases/download/v1.0.2/Happy-LLM-20261215.pdf) أو زر [Datawhale](https://www.datawhale.cn/learn/summary/179). يحمل الملف علامة مائية باسم Datawhale للحدّ من إعادة بيعه.
- تجد شرائح المحاضرات في [happy-llm-ppt](https://github.com/HZAI-ZJNU/happy-llm-ppt) أو في [صفحة الإصدارات](https://github.com/datawhalechina/happy-llm/releases).

## 📝 مقالات المجتمع

تجمع [مدوّنة Extra Chapter](./Extra-Chapter/) تجارب القرّاء وملاحظاتهم الدراسية باللغة الصينية.

- [لماذا نُجري الضبط الدقيق لنموذج يضمّ 600 مليون مُعامل؟](./Extra-Chapter/why-fine-tune-small-large-language-models/readme.md) · [不要葱姜蒜](https://github.com/KMnO4-zx) · 2025-07-11
- [جولة في مكوّنات المحوّل](./Extra-Chapter/transformer-architecture/) · [ditingdapeng](https://github.com/ditingdapeng) · 2025-07-14
- [المعالجة المسبقة للنصوص بالتفصيل](./Extra-Chapter/text-data-processing/readme.md) · [蔡鋆捷](https://github.com/xinala-781) · 2025-07-14
- [تجربة Qwen3-“VL” والضبط الدقيق بالدمج لنموذج صيني صغير متعدّد الوسائط](./Extra-Chapter/vlm-concatenation-finetune/README.md) · [ShaohonChen](https://github.com/ShaohonChen) · 2025-07-30
- [تحديد ميزانية التفكير في S1 باستخدام vLLM](./Extra-Chapter/s1-vllm-thinking-budget/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-08-03
- [استخدام الإشارات الدلالية الدقيقة في CDDRS لتحسين الاسترجاع في أنظمة RAG](./Extra-Chapter/CDDRS/readme.md) · [Hongru0306](https://github.com/Hongru0306) · 2025-08-21
- [كيف تولّد النماذج اللغوية الرموز؟](./Extra-Chapter/generation-method/readme.md) · [不要葱姜蒜](https://github.com/kmno4-zx) · 2025-10-17
- [التدريب المسبق لنماذج PyraLM من التجارب الأولى إلى تصدّر قائمتَي ترتيب](./Extra-Chapter/pyralm-slm-pretraining/readme.md) · [Lazyshu](https://github.com/lzy-wj) · 2026-12-25

## 🤝 المساهمة في المشروع

[افتح تذكرة على GitHub](https://github.com/datawhalechina/happy-llm/issues) لطرح سؤال أو الإبلاغ عن خطأ أو اقتراح موضوع. اذكر الفصل والقسم واللغة ليسهل على الآخرين العثور على المقطع المعني. نرحّب بطلبات الدمج لتصحيح المحتوى وتحسين الترجمة وإصلاح الشيفرة.

لمشاركة تجربة أو ملاحظات دراسية، راجع [دليل النشر في Extra Chapter](./Extra-Chapter/Readme.md). وللتعرّف إلى كيفية معاينة الموقع محليًا واستخدام مقاطع الشيفرة المشتركة، راجع [دليل الموقع](./website/README.md).

## 🙏 شكر وتقدير

### الفريق الأساسي

- [Zhixue Song (宋志学)](https://github.com/KMnO4-zx) — مسؤول المشروع، Datawhale
- [Yuheng Zou (邹雨衡)](https://github.com/logan-zou) — مسؤول المشروع، Datawhale وجامعة الأعمال والاقتصاد الدولي
- [Xinzhong Zhu (朱信忠)](https://xinzhongzhu.github.io/) — مستشار المشروع وكبير العلماء في Datawhale وأستاذ في معهد هانغتشو للذكاء الاصطناعي التابع لجامعة تشجيانغ للمعلمين

### المساهمون في Extra Chapter

- [ditingdapeng](https://github.com/ditingdapeng) — مهندس بنية تحتية سحابية
- [蔡鋆捷](https://github.com/xinala-781) — جامعة فوتشو
- [ShaohonChen](https://github.com/ShaohonChen) — مختبر 情感机器实验室 وجامعة شيديان
- [肖鸿儒 و庄健琨](https://github.com/Hongru0306) — جامعة تونغجي
- [Lazyshu](https://github.com/lzy-wj) — مختبر 情感机器实验室 وجامعة بكين للبريد والاتصالات

شكر خاص لـ[@Sm1les](https://github.com/Sm1les) على دعمه للمشروع، ولكل من ساهم فيه.

<div align="center">
  <a href="https://github.com/datawhalechina/happy-llm/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=datawhalechina/happy-llm" alt="المساهمون في Happy-LLM"/>
  </a>
</div>

## تطوّر عدد النجوم

<div align="center">
  <img src="./images/star-history-20251017.png" alt="تطوّر عدد نجوم Happy-LLM حتى أكتوبر 2025" width="90%">
  <p>⭐ إذا أفادتك الدورة، يمكنك منح المستودع نجمة على GitHub.</p>
</div>

## عن Datawhale

<div align="center">
  <img src="./images/datawhale.png" alt="رمز الاستجابة السريعة لحساب Datawhale على WeChat" width="30%">
  <p>امسح الرمز لمتابعة Datawhale على WeChat والحصول على مزيد من المواد التعليمية المفتوحة.</p>
</div>

## 📜 الترخيص

يتاح محتوى Happy-LLM بموجب [رخصة المشاع الإبداعي نَسب المُصنَّف – غير تجاري – الترخيص بالمثل 4.0 دولي](https://creativecommons.org/licenses/by-nc-sa/4.0/). تجد النص الكامل في [LICENSE.txt](./LICENSE.txt).

</div>

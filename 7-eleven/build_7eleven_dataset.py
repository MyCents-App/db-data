# -*- coding: utf-8 -*-
"""
Builds a categorized 7-Eleven (ALL Online) product dataset for MyCents.

Data below is REAL, extracted from live pages on www.allonline.7eleven.co.th
(the CP All / 7-Eleven Thailand online store), fetched 2026-08-19:
  - /bestseller/eat-drink/drink/   (beverages bestseller, page 1)
  - /supermarket/                  (landing preview across all subcategories)

name_th  = verbatim product name from the site (the field your Thai-OCR
           categorizer keys on)
name_en  = best-effort English gloss (ALL Online does NOT publish official
           English names; these are translations to help English/mixed OCR
           and human review). Blank where a faithful gloss wasn't obvious.
category = one of MyCents' 8 categories, assigned per the project rules:
           edible food/drink -> Food & Dining
           supplements/vitamins/personal care -> Health & Wellness
           cleaning/laundry/paper/household non-edible -> Groceries
           appliances/kitchenware/religious/gift -> Shopping
"""
import csv, json

SOURCE = "7-eleven-allonline"

# (name_th, name_en, brand, category, price_thb)
ROWS = [
    # ---------------- Food & Dining : Beverages / coffee-tea mixes / milk ----------------
    ("คิวมินซี ขมิ้นชันสกัด 150 มล. (แพ็ก 6 ขวด)", "Qminc turmeric extract drink 150ml (6-pack)", "คิวมินซี", "Food & Dining", 265),
    ("เนสกาแฟ 3in1 เบลนด์แอนด์บรู สูตรน้ำตาลน้อย 135 กรัม", "Nescafe 3in1 Blend & Brew less-sugar 135g", "Nescafe", "Food & Dining", 382),
    ("เนสกาแฟ เรดคัพ ถุง 40 กรัม", "Nescafe Red Cup instant coffee bag 40g", "Nescafe", "Food & Dining", 228),
    ("เนสกาแฟ เรดคัพ กล่อง 360 กรัม", "Nescafe Red Cup instant coffee box 360g", "Nescafe", "Food & Dining", 289),
    ("เนสกาแฟ เอสเปรสโซ 170 มล. (แพ็ก 30 กระป๋อง)", "Nescafe Espresso canned coffee 170ml (30-pack)", "Nescafe", "Food & Dining", 419),
    ("มอคโคน่า ทรีโอ 3in1 เอสเปรสโซ่ 1580 กรัม", "Moccona Trio 3in1 Espresso 1580g", "Moccona", "Food & Dining", 423),
    ("มอคโคน่า ซีเล็ค กาแฟสำเร็จรูป 70 กรัม (แพ็ก 3 ชิ้น)", "Moccona Select instant coffee 70g (3-pack)", "Moccona", "Food & Dining", 192),
    ("เบอร์ดี้ โรบัสต้า 170 มล. (ยกลัง 30 กระป๋อง)", "Birdy Robusta canned coffee 170ml (case of 30)", "Birdy", "Food & Dining", 418),
    ("เบอร์ดี้ แบล็ค สูตรน้ำตาลน้อย 170 มล.", "Birdy Black less-sugar canned coffee 170ml", "Birdy", "Food & Dining", 418),
    ("โอวัลติน 3in1 ออริจินอล 360 กรัม", "Ovaltine 3in1 Original 360g", "Ovaltine", "Food & Dining", 303),
    ("ไมโล", "Milo malt drink", "ไมโล", "Food & Dining", None),
    ("น้ำดื่มสิงห์ 1500 มล. (แพ็ก 6 ขวด)", "Singha drinking water 1500ml (6-pack)", "สิงห์", "Food & Dining", 99),
    ("น้ำดื่มสิงห์ 600 มล. (แพ็ก 12 ขวด)", "Singha drinking water 600ml (12-pack)", "สิงห์", "Food & Dining", 128),
    ("โซดาสิงห์ 325 มล. (แพ็ก 24 ขวด)", "Singha soda 325ml (24-pack)", "สิงห์", "Food & Dining", 195),
    ("น้ำดื่มเซเว่นซีเล็ค 600 มล. (แพ็ก 12 ขวด)", "7-Select drinking water 600ml (12-pack)", "เซเว่นซีเล็ค", "Food & Dining", 116),
    ("น้ำดื่มคริสตัล 600 มล. (แพ็ก 12 ขวด)", "Crystal drinking water 600ml (12-pack)", "คริสตัล", "Food & Dining", 118),
    ("น้ำดื่มเนสท์เล่เพียวไลฟ์ 600 มล. (แพ็ก 12 ขวด)", "Nestle Pure Life drinking water 600ml (12-pack)", "Nestle", "Food & Dining", 128),
    ("น้ำแร่ออลสปริง 600 มล. แพ็ก 12 ขวด", "AllSpring mineral water 600ml (12-pack)", "ออลสปริง", "Food & Dining", 103),
    ("น้ำแร่เพอร์ร่า 1500 มล. (แพ็ก 6 ขวด)", "Purra mineral water 1500ml (6-pack)", "Purra", "Food & Dining", 175),
    ("คาราบาวแดง 150 มล. (แพ็ก 10 ขวด)", "Carabao Red energy drink 150ml (10-pack)", "คาราบาว", "Food & Dining", 179),
    ("สปอนเซอร์ ออริจินัล 250 มล. (ยกลัง 24 ขวด)", "Sponsor Original sports drink 250ml (case of 24)", "สปอนเซอร์", "Food & Dining", 256),
    ("เรดบูล", "Red Bull energy drink", "เรดบูล", "Food & Dining", None),
    ("อิชิตันกรีนที น้ำผึ้งมะนาว 280 มล. (แพ็ก 6 ขวด)", "Ichitan Green Tea honey-lemon 280ml (6-pack)", "Ichitan", "Food & Dining", 104),
    ("อิชิตันกรีนที องุ่นเคียวโฮ 280 มล. (แพ็ก 6 ขวด)", "Ichitan Green Tea Kyoho grape 280ml (6-pack)", "Ichitan", "Food & Dining", 104),
    ("เซียโล่ ลิ้นจี่ 600 มล. (แพ็ก 12 ขวด)", "Cielo lychee drink 600ml (12-pack)", "CIELO", "Food & Dining", 159),
    ("เซียโล่ แอปเปิ้ล 600 มล. (แพ็ก 12 ขวด)", "Cielo apple drink 600ml (12-pack)", "CIELO", "Food & Dining", 159),
    ("เป๊ปซี่ 1.95 ลิตร (แพ็ก 6 ขวด)", "Pepsi 1.95L (6-pack)", "Pepsi", "Food & Dining", 231),
    ("บิวติดริ้งคอลลาสกิน 360 มล. (ยกลัง 24 ขวด)", "Beauti Drink Colla Skin 360ml (case of 24)", "Sappe", "Food & Dining", 369),
    ("โฟร์โมสต์ โอเมก้า 369 นมยูเอชที รสจืด 180 มล.", "Foremost Omega 369 UHT plain milk 180ml", "Foremost", "Food & Dining", 349),
    ("ไทย-เดนมาร์ค นมUHT รสจืด 180 มล. (ยกลัง 36 กล่อง)", "Thai-Denmark UHT plain milk 180ml (case of 36)", "ไทย-เดนมาร์ค", "Food & Dining", 371),
    ("ดีน่า นมถั่วเหลืองUHT ไฮโปรตีน 230 มล.", "DNA soy milk UHT hi-protein 230ml", "DNA", "Food & Dining", 432),
    ("คาร์เนชั่น ครีมเทียมข้นหวาน 2 กิโลกรัม", "Carnation sweetened creamer 2kg", "คาร์เนชั่น", "Food & Dining", 129),

    # ---------------- Food & Dining : Dry goods / rice / oil / seasoning / instant ----------------
    ("มิตรผล น้ำตาลทรายขาวบริสุทธิ์ 1 กิโลกรัม", "Mitr Phol refined white sugar 1kg", "มิตรผล", "Food & Dining", 675),
    ("ษฎา น้ำตาลทรายขาวบริสุทธิ์ 1 กิโลกรัม", "Sada refined white sugar 1kg", "ษฎา", "Food & Dining", 54),
    ("แสนดี ข้าวขาวหอมมะลิ 100% 5 กิโลกรัม", "Saen Dee jasmine white rice 100% 5kg", "แสนดี", "Food & Dining", 195),
    ("ฉัตร ข้าวหอมมะลิใหม่ 100% 5 กิโลกรัม", "Chatra new-crop jasmine rice 100% 5kg", "ฉัตร", "Food & Dining", 245),
    ("กุ๊ก น้ำมันถั่วเหลือง 1 ลิตร", "Cook soybean oil 1L", "กุ๊ก", "Food & Dining", 104),
    ("โอก้า น้ำมันปาล์ม 1 ลิตร", "Oka palm oil 1L", "โอก้า", "Food & Dining", 98),
    ("อายิโนะโมะโต๊ะ ผงชูรส 1 กิโลกรัม", "Ajinomoto MSG seasoning 1kg", "อายิโนะโมะโต๊ะ", "Food & Dining", 226),
    ("รสดี ซุปผงรสหมู 800 กรัม", "Rosdee pork stock seasoning powder 800g", "รสดี", "Food & Dining", 98),
    ("ทิพรส น้ำปลาแท้ 700 มล.", "Tipparos fish sauce 700ml", "ทิพรส", "Food & Dining", 63),
    ("เด็กสมบูรณ์ ซีอิ๊วขาวฉลากแดง 700 มล.", "Dek Som Boon light soy sauce (red label) 700ml", "เด็กสมบูรณ์", "Food & Dining", 50),
    ("เด็กสมบูรณ์ ซีอิ๊วดำฉลากส้ม 940 กรัม", "Dek Som Boon black soy sauce (orange label) 940g", "เด็กสมบูรณ์", "Food & Dining", 58),
    ("แม่ครัว ซอสหอยนางรม 600 มล.", "Maekrua oyster sauce 600ml", "แม่ครัว", "Food & Dining", 106),
    ("ภูเขาทอง ซอสปรุงรสฝาเขียว 1 ลิตร", "Golden Mountain seasoning sauce (green cap) 1L", "ภูเขาทอง", "Food & Dining", 112),
    ("เฮลซ์บลูบอย น้ำหวานเข้มข้นกลิ่นสละ 710 มล.", "Hale's Blue Boy salak syrup 710ml", "เฮลซ์บลูบอย", "Food & Dining", 138),
    ("มาม่า รสต้มยำกุ้ง 55 กรัม แพ็ก 10 ซอง", "Mama tom yum kung instant noodles 55g (10-pack)", "มาม่า", "Food & Dining", 67),
    ("มาม่าออเรียนทัลคิตเชน รสผัดไข่เค็ม 85 กรัม (แพ็ก 4 ซอง)", "Mama Oriental Kitchen salted-egg stir-fry 85g (4-pack)", "มาม่า", "Food & Dining", 58),
    ("ยำยำช้างน้อย รสข้าวโพด 120 กรัม", "Yum Yum Jumbo corn flavor instant noodles 120g", "ยำยำ", "Food & Dining", 49),
    ("นิสชินซอง รสไก่เผ็ดเกาหลี 60 กรัม แพ็ก 5 ซอง", "Nissin Cup spicy Korean chicken 60g (5-pack)", "นิสชิน", "Food & Dining", 45),
    ("มังกรคู่บิ๊กคัพ วุ้นเส้นก๋วยเตี๋ยวเรือน้ำตก 75กรัม", "Double Dragon Big Cup boat-noodle glass noodles 75g", "มังกรคู่", "Food & Dining", 175),
    ("เคลล็อกส์ คอร์นเฟลกส์ 500 กรัม", "Kellogg's Corn Flakes 500g", "เคลล็อกส์", "Food & Dining", 145),

    # ---------------- Food & Dining : Snacks / chocolate / candy ----------------
    ("ทาโร ปลาสวรรค์รสเข้มข้น 20 กรัม", "Taro fish snack rich flavor 20g", "ทาโร", "Food & Dining", 90),
    ("เลย์คลาสสิค รสมันฝรั่งแท้ 46 กรัม", "Lay's Classic original potato chips 46g", "เลย์", "Food & Dining", 102),
    ("เลย์คลาสสิค รสโนริสาหร่าย 46 กรัม", "Lay's Classic nori seaweed 46g", "เลย์", "Food & Dining", 126),
    ("เลย์สแตคส์ รสมันฝรั่งออริจินัล 42 กรัม (แพ็ก 6 กระป๋อง)", "Lay's Stax original 42g (6-pack)", "เลย์", "Food & Dining", 96),
    ("โดริโทส รสนาโชชีส 50 กรัม", "Doritos nacho cheese 50g", "โดริโทส", "Food & Dining", 114),
    ("ชีโตส รสอเมริกันชีส 64 กรัม", "Cheetos American cheese 64g", "ชีโตส", "Food & Dining", 114),
    ("ซันไบทส์ รสออริจินอล 50 กรัม", "Sunbites original 50g", "ซันไบทส์", "Food & Dining", 90),
    ("พริงเกิลส์ รสซาวครีมและหัวหอม 42 กรัม", "Pringles sour cream & onion 42g", "พริงเกิลส์", "Food & Dining", 160),
    ("ทวิสตี้ ทไวซ์ดาร์คช็อกโกแลต 57 กรัม", "Twistko twice dark chocolate 57g", "ทวิสตี้", "Food & Dining", 114),
    ("เถ้าแก่น้อย สาหร่ายอบ รสออริจินัล 4 กรัม (แพ็ก 6 ชิ้น)", "Tao Kae Noi roasted seaweed original 4g (6-pack)", "เถ้าแก่น้อย", "Food & Dining", 112),
    ("ฮานามิ รสดั้งเดิม 52 กรัม", "Hanami original prawn crackers 52g", "ฮานามิ", "Food & Dining", 70),
    ("ตะวัน รสกุ้งกรอบ 67 กรัม", "Tawan crispy prawn snack 67g", "ตะวัน", "Food & Dining", 240),
    ("ยูโร่ คัสตาร์ดเค้ก 144 กรัม (กล่อง 6 ชิ้น)", "Euro custard cake 144g (box of 6)", "ยูโร่", "Food & Dining", 79),
    ("เบงเบง เวเฟอร์รสช็อกโกแลต 20 กรัม (แพ็ก 12 ชิ้น)", "Beng Beng chocolate wafer 20g (12-pack)", "เบงเบง", "Food & Dining", 54),
    ("กูลิโกะ แอลฟี่รสช็อกโกแลต 31 กรัม", "Glico Alfie chocolate 31g", "กูลิโกะ", "Food & Dining", 109),
    ("โกริโกะ สาหร่ายแซนวิชรสออริจินอล 30 กรัม (แพ็ก 3 ชิ้น)", "Gorico seaweed sandwich snack original 30g (3-pack)", "โกริโกะ", "Food & Dining", 112),
    ("ฮอลล์ เอ็กซ์เอส ลูกอมชูการ์ฟรี วอเตอร์เมลอน 12 กรัม", "Halls XS sugar-free candy watermelon 12g", "ฮอลล์", "Food & Dining", 174),
    ("ปีโป้ เยลลี่รวมรสผลไม้ 587.5 กรัม", "Pipo mixed-fruit jelly 587.5g", "ปีโป้", "Food & Dining", 68),
    ("เจเล่ชิววี่ คามุคามุ ชาดำสตรอว์เบอรี่ 150 ก.", "Jele Chewy Kamu Kamu black-tea strawberry 150g", "Jele", "Food & Dining", 79),

    # ---------------- Food & Dining : Fresh food / dairy / bakery / ready meals ----------------
    ("เลอแปง ขนมปังแซนด์วิช 480 กรัม (แพ็ก 3 ชิ้น)", "Le Pan sandwich bread 480g (3-pack)", "เลอแปง", "Food & Dining", 115),
    ("นมสดพาสฯเมจิ ไฮโปรตีน 350 มล. ช็อกโกแลต", "Meiji hi-protein pasteurized milk chocolate 350ml", "เมจิ", "Food & Dining", 125),
    ("นมเปรี้ยวบีทาเก้นพร่อง ขวด 300 มล. (แพ็ก 6 ขวด)", "Betagen low-fat drinking yogurt 300ml (6-pack)", "บีทาเก้น", "Food & Dining", 118),
    ("นมเปรี้ยวดัชมิลล์ 100 มล. ผลไม้รวม แพ็ก 6", "Dutch Mill mixed-fruit yogurt drink 100ml (6-pack)", "Dutchmill", "Food & Dining", 46),
    ("ดัชชี่ โยเกิร์ต โพรไบโอติก ผสมสตรอเบอร์รี 125 กรัม (แพ็ก 4 ชิ้น)", "Dutchie probiotic yogurt strawberry 125g (4-pack)", "ดัชชี่", "Food & Dining", 52),
    ("โยเกิร์ต รสออริจินัล (ตราเมจิ) 90 กรัม แพ็ก 4", "Meiji original yogurt 90g (4-pack)", "เมจิ", "Food & Dining", 39),
    ("ซีพี ไข่ขาวเหลวพาสเจอร์ไรซ์ 430 มล.", "CP pasteurized liquid egg white 430ml", "ซีพี", "Food & Dining", 80),
    ("ซีพี โบโลน่าพริก 135 กรัม", "CP chili bologna 135g", "ซีพี", "Food & Dining", 36),
    ("ซูเปอร์เชฟ ไส้กรอกค็อกเทลไก่ 280 กรัม", "Super Chef chicken cocktail sausage 280g", "ซูเปอร์เชฟ", "Food & Dining", 49),
    ("อีซี่โก ปลาแซลมอนย่างพร้อมซอสเทอริยากิแช่แข็ง", "EzyGo grilled salmon with teriyaki sauce (frozen)", "อีซี่โก", "Food & Dining", 205),
    ("ข้าวขาหมูคากิและไข่พะโล้ (ตราซีพี) 340 กรัม", "CP braised pork leg rice with egg 340g", "ซีพี", "Food & Dining", 59),
    ("อกไก่นุ่มกระเทียมพริกไทย ซีพี 80 กรัม", "CP tender chicken breast garlic-pepper 80g", "ซีพี", "Food & Dining", 40),
    ("เต้าหู้หลอดไข่ไก่ ซีพีดีไลท์ (แพ็ก 4 ชิ้น)", "CP Delight egg tofu tube (4-pack)", "ซีพี", "Food & Dining", 38),
    ("มินนะมาเมะ ถั่วแระญี่ปุ่นแช่แข็ง 320 กรัม", "Minna Mame frozen edamame 320g", "มินนะมาเมะ", "Food & Dining", 45),
    ("เลดี้เจน เค้กฝอยทองมะพร้าวอ่อน 0.5 ปอนด์", "Lady Jane foi thong young-coconut cake 0.5 lb", "เลดี้เจน", "Food & Dining", 199),
    ("ขนมทองหยอด 500 กรัม", "Thong Yod (Thai golden-drop dessert) 500g", "", "Food & Dining", 99),

    # ---------------- Health & Wellness : supplements / vitamins / tonics / medical ----------------
    ("The Nature สารสกัดจากเมล็ดองุ่น 1,000 มก. 30 เม็ด", "The Nature grape-seed extract 1000mg, 30 tablets", "The Nature", "Health & Wellness", 199),
    ("Biocap ซิงค์ 30 แคปซูล", "Biocap Zinc, 30 capsules", "Biocap", "Health & Wellness", 149),
    ("Biocap วิตามินบีรวม 30 แคปซูล", "Biocap Vitamin B complex, 30 capsules", "Biocap", "Health & Wellness", 149),
    ("ดร.พงศ์ ทริปเปิล ซี1000 วิตามินซี 1000 มก. 60 เม็ด", "Dr.Pong Triple C1000 vitamin C 1000mg, 60 tablets", "ดร.พงศ์", "Health & Wellness", 315),
    ("บีไวส์ ไบโอ ซี 1000 มก. 15 เม็ด", "B-Wise Bio C 1000mg, 15 tablets", "บีไวส์", "Health & Wellness", 139),
    ("DHC วิตามิน ซี 30 วัน 60 แคปซูล", "DHC Vitamin C 30-day, 60 capsules", "DHC", "Health & Wellness", 149),
    ("VISTRA แซลมอน ฟิชออย 20 แคปซูล แพ็กคู่", "Vistra Salmon Fish Oil, 20 capsules (twin pack)", "VISTRA", "Health & Wellness", 129),
    ("Nuui หนุย คอลลาเจน ไตรเปปไทด์ 10,000 มก. 6 ซอง", "Nuui collagen tripeptide 10000mg, 6 sachets", "Nuui", "Health & Wellness", 159),
    ("Brand's ซุปไก่สกัดผสมวิตามินบีคอมเพล็กซ์และธาตุเหล็ก 60 เม็ด", "Brand's chicken essence with B-complex & iron, 60 tablets", "Brand's", "Health & Wellness", 349),
    ("แบรนด์โกลด์ ซุปไก่สกัด แมกนีเซียม 70 มล. แพ็ก 12 ขวด", "Brand's Gold chicken essence + magnesium 70ml (12-pack)", "Brand's", "Health & Wellness", 579),
    ("สก๊อตรังนกแท้ หวานน้อย ออริจินัล 150 มล. แพ็ก 6 ขวด", "Scotch genuine bird's nest less-sweet 150ml (6-pack)", "Scotch", "Health & Wellness", 435),
    ("เอนชัวร์ วานิลลา 60.6 กรัม (แพ็ก 6)", "Ensure vanilla 60.6g (6-pack)", "เอนชัวร์", "Health & Wellness", 575),
    ("นมผงเอนชัวร์ โกลด์ กลิ่นวานิลลา 380 กรัม", "Ensure Gold vanilla powder 380g", "เอนชัวร์", "Health & Wellness", 539),
    ("Posh Medica ซี ไฟเบอร์ ส้มเขียวหวาน 18 กรัม 6 ซอง", "Posh Medica C Fiber tangerine 18g, 6 sachets", "Posh Medica", "Health & Wellness", 222),
    ("เซอร์เทนตี้ ผ้าอ้อมผู้ใหญ่ แบบเทป XL-XXL 19 ชิ้น", "Certainty adult tape diapers XL-XXL, 19 pcs", "เซอร์เทนตี้", "Health & Wellness", 445),
    ("ไลฟ์รี่ กางเกงซึมซับสบาย ยกลัง 3 ห่อ (M-XL)", "Lifree absorbent pants, case of 3 packs (M-XL)", "ไลฟ์รี่", "Health & Wellness", 809),

    # ---------------- Health & Wellness : personal care (skin / hair / oral / body) ----------------
    ("บิโอเร ยูวี อะควาริช วอเตอร์รี่ เอสเซนส์ ซันสกรีน SPF50+ 15 มล.", "Biore UV Aqua Rich Watery Essence sunscreen SPF50+ 15ml", "บิโอเร", "Health & Wellness", 129),
    ("เซตาฟิล เดย์ลี่ เฟเชียล คลีนเซอร์ 236 มล.", "Cetaphil Daily Facial Cleanser 236ml", "เซตาฟิล", "Health & Wellness", 379),
    ("Clear Nose เซรั่มกันแดด UV Sun Serum SPF50+ 28 มล.", "Clear Nose UV Sun Serum SPF50+ 28ml", "Clear Nose", "Health & Wellness", 196),
    ("เซราวี อินวิซิเบิ้ล ไฮเดรติ้ง ซันสกรีน 75 มล.", "CeraVe Invisible Hydrating Sunscreen 75ml", "เซราวี", "Health & Wellness", 499),
    ("นีเวียคลีนซิ่งไมเซล่าวอเตอร์แอคเน่แคร์ 125 มล.", "Nivea Cleansing Micellar Water acne care 125ml", "นีเวีย", "Health & Wellness", 109),
    ("พอนด์ส โฟมล้างหน้า ไบรท์ มิราเคิล 50 กรัม (แพ็ก 3 ชิ้น)", "Pond's Bright Miracle face wash foam 50g (3-pack)", "พอนด์ส", "Health & Wellness", 207),
    ("ซิสเท็มม่า ยาสีฟัน อัลตร้า แคร์&โพรเทค ไอซี่มิ้นต์ 80 กรัม (แพ็ก 6 ชิ้น)", "Systema Ultra Care & Protect Icy Mint toothpaste 80g (6-pack)", "ซิสเท็มม่า", "Health & Wellness", 162),
    ("คอลเกต ยาสีฟัน รสยอดนิยม 100 กรัม (แพ็ก 6 ชิ้น)", "Colgate Great Regular Flavor toothpaste 100g (6-pack)", "คอลเกต", "Health & Wellness", 177),
    ("คอลเกต น้ำยาบ้วนปากพลักซ์ เปปเปอร์มินต์ 250 มล.", "Colgate Plax Peppermint mouthwash 250ml", "คอลเกต", "Health & Wellness", 87),
    ("แพนทีน แชมพู แฮร์ฟอลคอนโทรล 380 มล.", "Pantene Hair Fall Control shampoo 380ml", "แพนทีน", "Health & Wellness", 189),
    ("ซันซิล แชมพู เฮลธีเออร์ & ลอง 325 มล. แพ็กคู่", "Sunsilk Healthier & Long shampoo 325ml (twin pack)", "ซันซิล", "Health & Wellness", 169),
    ("เฮดแอนด์โชว์เดอร์ แชมพู คูลเมนทอล 190 มล. (แพ็ก 3 ชิ้น)", "Head & Shoulders Cool Menthol shampoo 190ml (3-pack)", "เฮดแอนด์โชว์เดอร์", "Health & Wellness", 255),
    ("โชกุบุสซึ ครีมอาบน้ำ ชมพู 400 มล.", "Shokubutsu shower cream (pink) 400ml", "โชกุบุสซึ", "Health & Wellness", 125),
    ("อาเซปโซ บอดี้ วอช ไฮจินิค เฟรช 450 มล.", "Asepso Hygienic Fresh body wash 450ml", "อาเซปโซ", "Health & Wellness", 195),
    ("เบนเนท สบู่วิตามินซีแอนด์อี ส้ม 130 กรัม (แพ็ก 4 ก้อน)", "Bennett vitamin C&E soap orange 130g (4-bar)", "เบนเนท", "Health & Wellness", 195),
    ("ทเวลฟ์พลัส โรลออน ดับเบิ้ลไวท์ ซากุระ 20 มล. (แพ็ก 3 ชิ้น)", "Twelve Plus Double White Sakura roll-on 20ml (3-pack)", "ทเวลฟ์พลัส", "Health & Wellness", 140),
    ("12Plus แป้งเย็นเอ็กซ์ตร้าคูลชมพู 140 กรัม (แพ็ก 3 ชิ้น)", "12Plus Extra Cool powder pink 140g (3-pack)", "ทเวลฟ์พลัส", "Health & Wellness", 180),
    ("วาสลีน โลชัน เฮลธี ไบร์ทยูวี 300 มล. (แพ็กคู่)", "Vaseline Healthy Bright UV lotion 300ml (twin pack)", "วาสลีน", "Health & Wellness", 199),
    ("ซิตร้า โลชั่น AHA ทานาคา ยูวี 320 มล.", "Citra AHA Tanaka UV lotion 320ml", "ซิตร้า", "Health & Wellness", 165),
    ("เบบี้มายด์ น้ำยาล้างจุดซ่อนเร้น เทนเดอร์ทัช 150 มล.", "Babi Mild feminine wash Tender Touch 150ml", "เบบี้มายด์", "Health & Wellness", 155),

    # ---------------- Groceries : household non-edible (cleaning / laundry / paper) ----------------
    ("บรีส เอกเซล น้ำยาซักผ้า กลิ่น เฮฟเวน บลอสซั่ม 550 มล.", "Breeze Excel liquid detergent Heaven Blossom 550ml", "บรีส", "Groceries", 79),
    ("บรีสเอกเซล ผงซักฟอก แอคทีฟเฟรช 1,800 กรัม", "Breeze Excel powder detergent Active Fresh 1800g", "บรีส", "Groceries", 185),
    ("โอโม พลัส น้ำยาซักผ้า พิงค์ ฟลอรัล คิส 1200 มล.", "Omo Plus liquid detergent Pink Floral Kiss 1200ml", "โอโม", "Groceries", 119),
    ("ไฟน์ไลน์พลัส น้ำยาซักผ้า ซักกลางคืน 1250 มล.", "Fineline Plus night-wash liquid detergent 1250ml", "ไฟน์ไลน์", "Groceries", 179),
    ("แอทแทค น้ำยาซักผ้า เลดี้ อิลิแกนท์ สูตรน้ำ 600 มล.", "Attack Lady Elegant liquid detergent 600ml", "แอทแทค", "Groceries", 95),
    ("คอมฟอร์ท น้ำยาปรับผ้านุ่ม อัลตร้าฟ้า 1,050 มล.", "Comfort fabric softener Ultra Blue 1050ml", "คอมฟอร์ท", "Groceries", 99),
    ("ดาวน์นี่ น้ำยาปรับผ้านุ่ม แพชชัน 300 มล.", "Downy fabric softener Passion 300ml", "ดาวน์นี่", "Groceries", 93),
    ("ไฮยีน น้ำยาปรับผ้านุ่ม สีแดง 1800 มล.", "Hygiene fabric softener (red) 1800ml", "ไฮยีน", "Groceries", 90),
    ("โอโม น้ำยาล้างจาน 400 มล.", "Omo dishwashing liquid 400ml", "โอโม", "Groceries", 53),
    ("ซันไลต์ เลมอน แกลลอน 3200 มล.", "Sunlight lemon dishwashing liquid 3200ml", "ซันไลต์", "Groceries", 179),
    ("โทมิ น้ำยาล้างห้องน้ำ สีม่วง 850 มล. (แพ็ก 3 ชิ้น)", "Tomi toilet cleaner (purple) 850ml (3-pack)", "โทมิ", "Groceries", 139),
    ("วิกซอลสมาร์ท ม่วง 900 มล. (แพ็ก 3 ชิ้น)", "Vixol Smart (purple) toilet cleaner 900ml (3-pack)", "วิกซอล", "Groceries", 111),
    ("เกลด เซ็นท์เต็ดเจลหอมปรับอากาศ กลิ่นโอเชี่ยน 180 กรัม", "Glade scented gel air freshener Ocean 180g", "เกลด", "Groceries", 89),
    ("อาท เหยื่อดักแมลงวัน 39 กรัม (แพ็ก 3 ชิ้น)", "ARS fly-bait trap 39g (3-pack)", "อาท", "Groceries", 199),
    ("คลีเน็กซ์ กระดาษเช็ดหน้าซอฟบ๊อกซ์ (แพ็ก 2 ห่อ)", "Kleenex facial tissue soft box (2-pack)", "คลีเน็กซ์", "Groceries", 147),
    ("สก๊อตต์ทาวเวล แบบแผ่น 84 แผ่น (1 แพ็ก/3 ห่อ)", "Scott paper towel 84 sheets (pack of 3 rolls)", "สก๊อตต์", "Groceries", 89),

    # ---------------- Shopping : small kitchen appliances ----------------
    ("SMARTHOME หม้อทอดไร้น้ำมัน 5.5 ลิตร รุ่น MV-1406", "Smarthome air fryer 5.5L model MV-1406", "SMARTHOME", "Shopping", 779),
    ("SMARTHOME กาต้มน้ำไฟฟ้า 1.8 ลิตร รุ่น CA-2024", "Smarthome electric kettle 1.8L model CA-2024", "SMARTHOME", "Shopping", 199),
    ("My Home หม้อหุงข้าว 1.8 ลิตร รุ่น A706T-MH", "My Home rice cooker 1.8L model A706T-MH", "My Home", "Shopping", 399),
    ("SAMSUNG ไมโครเวฟ 20L รุ่น MS20A3010ALST", "Samsung microwave 20L model MS20A3010ALST", "SAMSUNG", "Shopping", 1850),
    ("ACONATIC ตู้เย็น 2 ประตู รุ่น AN FR220 ขนาด 7.8Q", "Aconatic 2-door refrigerator 7.8 cu.ft model AN-FR220", "ACONATIC", "Shopping", 4990),
    ("SMARTHOME เครื่องปั่นอเนกประสงค์ รุ่น BD-1510", "Smarthome multi-purpose blender model BD-1510", "SMARTHOME", "Shopping", 386),
    ("SMARTHOME เตาแก๊สสแตนเลส SM-GA2H-03", "Smarthome stainless gas stove SM-GA2H-03", "SMARTHOME", "Shopping", 569),

    # ---------------- Shopping : kitchenware / household goods ----------------
    ("TIN TIN กระทะเทฟล่อนก้นลึก ขนาด 18cm. รุ่น B00023", "Tin Tin deep non-stick pan 18cm model B00023", "TIN TIN", "Shopping", 169),
    ("Sunday Story แก้วน้ำเก็บความเย็นพาสเทล", "Sunday Story pastel insulated tumbler", "Sunday Story", "Shopping", 199),
    ("Zebra ช้อน-ส้อมลายหยดน้ำ", "Zebra spoon & fork water-drop pattern", "Zebra", "Shopping", 159),
    ("Seagull กรรไกรอเนกประสงค์ รุ่น คอมฟี่", "Seagull multi-purpose scissors Comfy", "Seagull", "Shopping", 119),
    ("กระดาษรองหม้อทอด 20 CM. (90 ชิ้นแถมฟรี 40 ชิ้น)", "Air-fryer liner paper 20cm (90 + 40 free)", "", "Shopping", 99),

    # ---------------- Shopping : religious items / gift baskets ----------------
    ("กระเช้าแบรนด์สำเร็จรูปแบบที่ 3 (New look)", "Brand's ready gift basket type 3 (New look)", "Brand's", "Shopping", 489),
    ("เจริญบุญ ชุดตักบาตรอาหารแห้ง", "Charoen Boon dry-food alms set", "เจริญบุญ", "Shopping", 45),
    ("ธรรมมงคล เทียนพรรษา ขนาด 5X50 แกะสลักลาย (คู่)", "Thammongkol Buddhist Lent candle 5x50 carved (pair)", "ธรรมมงคล", "Shopping", 359),
    ("บุญรักษา ธูปหอมไร้ควัน 10 นิ้ว", "Boonraksa smokeless incense 10 inch", "บุญรักษา", "Shopping", 45),
    ("พระยานาค ไม้ขีดไฟกลักใหญ่ 180 ก้าน (แพ็ก 10 กล่อง)", "Phaya Nak large matchbox 180 sticks (10-box)", "พระยานาค", "Shopping", 85),
]

def dedup(rows):
    seen, out = set(), []
    for r in rows:
        key = r[0].strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out

rows = dedup(ROWS)

records = [{
    "name_th": r[0], "name_en": r[1], "brand": r[2],
    "category": r[3], "price_thb": r[4], "source": SOURCE,
} for r in rows]

with open("7eleven_products_sample.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["name_th", "name_en", "brand", "category", "price_thb", "source"])
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], "" if r[4] is None else r[4], SOURCE])

with open("7eleven_products_sample.json", "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

from collections import Counter
c = Counter(r[3] for r in rows)
print(f"total unique products: {len(rows)}")
for cat, n in c.most_common():
    print(f"  {cat:20s} {n}")

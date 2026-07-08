# ELF 2 语音规则 DSL
# 说明：
# 1. replies 里放固定回复模板
# 2. keywords 里放流程控制关键词，使用 | 分隔多个候选
# 3. intents 里放状态查询匹配规则：
#    - | 表示“或”
#    - + 或 & 表示“且”，例如：前方+人

[replies]
greeting = 您好，请问有什么吩咐？
server_message_ready = 请讲，我将转发给服务器。
server_message_sent = 已转发给服务器。
server_message_fail = 转发失败，请重试。
server_cancel = 已取消发送。
rescue_prompt = 检测到摔倒，请问是否需要发送救援请求？
rescue_sent = 已发送救援请求。
rescue_cancel = 好的，不发送救援请求。
rescue_auto_sent = 10秒未回复，已自动发送救援请求。
rescue_confirm_hint = 请回答需要救援，或不用救援。
unknown = 收到，请再说具体需求。
smoke_unavailable = 当前未接入烟雾传感器。
temp_humi_unavailable = 当前温湿度暂时无法读取。
temp_unavailable = 当前温度暂时无法读取。
humi_unavailable = 当前湿度暂时无法读取。
no_person = 前方未检测到人员。
person_count_only = 前方检测到{person_count}人。
person_distance = 前方检测到{person_count}人，最近{person_distance}。
person_detected_log = 前方有人。
person_detected_log_distance = 前方有人，最近{person_distance}。
person_left_log = 人员已离开监控画面。
warning_person_detected = 前方有人，请注意！
low_light_ir_hint = 光照较暗，可以开启红外识别
suspect_limb_log = 检测到疑似肢体。
suspect_limb_detected_log = 检测到疑似肢体。
suspect_limb_detected_log_distance = 检测到疑似肢体，最近{suspect_limb_distance}。
warning_suspect_limb = 检测到疑似肢体，请注意！

[keywords]
wake = 小d小d | 小d | 小迪小迪 | 小滴小滴 | 小弟小弟 | 晓迪晓迪 | 小v小弟 | 小v小d | 小v | 小微小弟 | 小v小迪
server_contact = 联系总部 | 联系服务器 | 联系后台 | 呼叫总部 | 呼叫服务器 | 发送到服务器 | 发送给服务器 | 上报总部
server_cancel = 取消发送 | 不用发送 | 取消上报 | 算了
rescue_positive = 需要救援 | 需要 | 求救 | 救命 | 发送救援 | 发送求援 | 呼叫救援 | 要救援
rescue_negative = 不用救援 | 不需要 | 没事 | 不用 | 不用了 | 没问题 | 一切正常 | 不必

[intents]
temp_humi = 温度&湿度
temp = 温度
humi = 湿度
smoke = 烟雾 | 烟感 | 有烟 | 浓烟 | 烟大
person = 人员 | 距离 | 几个人 | 前方+人 | 前面+人 | 目标人员

using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Globalization;

namespace DefectVision.UI;

internal sealed class SteelForm : Form
{
    readonly Color accent = Color.FromArgb(87, 224, 194);
    readonly PictureBox view = new() { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.FromArgb(9,17,24) };
    readonly FlowLayoutPanel controls = new() { Dock=DockStyle.Top, Height=54, AutoSize=true, Padding=new Padding(6) };
    readonly Label state = new() { Dock=DockStyle.Bottom, Height=56, Padding=new Padding(12,8,0,0), Text="选择图片或视频，或连接相机。候选区域仅供复核。" };
    readonly Label result = new() { Dock=DockStyle.Top, Height=74, Padding=new Padding(6), Text="等待采集", Font=new Font("Microsoft YaHei UI",11,FontStyle.Bold) };
    readonly ListBox details = new() { Dock=DockStyle.Fill, BackColor=Color.FromArgb(26,40,51), ForeColor=Color.White, BorderStyle=BorderStyle.None, HorizontalScrollbar=true };
    readonly NumericUpDown camera = Number(0,32,0), unit=Number(0,255,1), port=Number(1,65535,502), address=Number(0,65535,0);
    readonly NumericUpDown length = new() { Minimum=.001M, Maximum=100000, DecimalPlaces=3, Value=10, Width=106 };
    readonly TextBox host = new() { Text="127.0.0.1", Width=130 };
    readonly CheckBox plc = new() { Text="PLC 触发（只读）", AutoSize=true, Margin=new Padding(8) };
    readonly ListBox batch = new() { Dock=DockStyle.Fill, BackColor=Color.FromArgb(26,40,51), ForeColor=Color.White, HorizontalScrollbar=true, BorderStyle=BorderStyle.None };
    readonly Label summary = new() { Dock=DockStyle.Top, Height=42, Text="图片结果 · 点击行回看", ForeColor=Color.Turquoise };
    readonly List<(string path,JsonElement data)> images=new();
    int hits,failed;
    readonly List<string> log = new();
    readonly Button stop;
    readonly string root = FindRoot();
    Process? worker;
    CancellationTokenSource? active;
    PointF? start, end;
    bool calibrating;
    double scale;
    string calibrationKey="", source="";
    int inspected, flagged;
    double[][] spans=Array.Empty<double[]>();
    string[] tags=[];
    int[][] boxes=Array.Empty<int[]>();
    static NumericUpDown Number(int min,int max,int val) => new(){ Minimum=min, Maximum=max, Value=val, Width=74 };
    static string FindRoot()
    {
        foreach(var dir in new[]{AppContext.BaseDirectory,Environment.CurrentDirectory})
            for(DirectoryInfo? d=new(dir);d!=null;d=d.Parent)
                if(File.Exists(Path.Combine(d.FullName,"scripts","steel_worker.py"))) return d.FullName;
        return Environment.CurrentDirectory;
    }

    public SteelForm()
    {
        Text="Defect Vision   /   钢带六类缺陷复核站";
        Font=new Font("Microsoft YaHei UI",10);
        BackColor=Color.FromArgb(17,29,39); ForeColor=Color.WhiteSmoke;
        StartPosition=FormStartPosition.CenterScreen; ClientSize=new Size(1250,790); MinimumSize=new Size(980,650);
        var side=new Panel{ Dock=DockStyle.Right,Width=378,Padding=new Padding(8) };
        var tools=new FlowLayoutPanel{Dock=DockStyle.Top,AutoSize=true,Padding=new Padding(6)};
        var link=new FlowLayoutPanel{Dock=DockStyle.Top,AutoSize=true,Padding=new Padding(6)};
        var hint=new Label{Dock=DockStyle.Bottom,Height=107,Padding=new Padding(8),
            Text="划痕估算长短轴，其余为框宽高。\n倍率、距离或平面变化需重新标定。"};
        details.Dock=DockStyle.Top;details.Height=96;
        side.Controls.AddRange([batch,summary,details,hint,result]);
        batch.SelectedIndexChanged+=(_,_)=>{
            if(active!=null || batch.SelectedIndex<0)return;
            var row=images[batch.SelectedIndex];
            start=end=null;calibrating=false;
            if(row.data.TryGetProperty("invalid",out var issue)){
                var old=view.Image;view.Image=null;old?.Dispose();
                tags=[];boxes=[];spans=[];details.Items.Clear();result.Text="无效图像";
                state.Text=Path.GetFileName(row.path)+" · "+issue.GetString();return;
            }
            Display(row.data,"image",row.path,batch.SelectedIndex+1,true);
        };
        Controls.AddRange([view,side,state,tools,link,controls]);
        result.ForeColor=accent;
        void Caption(FlowLayoutPanel row,string text) => row.Controls.Add(new Label{Text=text,AutoSize=true,Margin=new Padding(7,7,4,4)});
        Button ActionButton(FlowLayoutPanel row,string text,Action action)
        {
            var b=new Button{Text=text,AutoSize=true,Height=36,FlatStyle=FlatStyle.Flat,BackColor=Color.FromArgb(31,65,79),Padding=new Padding(6,1,6,1)};
            b.FlatAppearance.BorderSize=0; b.Click+=(_,_)=>action(); row.Controls.Add(b); return b;
        }
        Caption(controls,"STEEL   /   06");
        ActionButton(controls,"示例检测",Demo);
        ActionButton(controls,"图片批检",()=>Choose(false));
        ActionButton(controls,"视频检测",()=>Choose(true));
        Caption(controls,"相机");controls.Controls.Add(camera);
        ActionButton(controls,"连续采集",()=>Run("camera",[camera.Value.ToString()]));
        stop=ActionButton(controls,"停止",()=>{active?.Cancel(); Kill();});
        stop.Enabled=false;stop.BackColor=Color.FromArgb(148,62,48);
        ActionButton(controls,"导出记录",Export);
        link.Controls.Add(plc); Caption(link,"地址");link.Controls.Add(host);Caption(link,"端口");link.Controls.Add(port);
        Caption(link,"单元");link.Controls.Add(unit);Caption(link,"寄存器偏移");link.Controls.Add(address);
        Caption(link,"0 → 1 触发");
        Caption(tools,"参考长度 mm");tools.Controls.Add(length);
        ActionButton(tools,"两点标定",()=>BeginMeasure(true));
        ActionButton(tools,"两点测距",()=>BeginMeasure(false));
        ActionButton(tools,"清除标定",()=>{scale=0;start=end=null;calibrating=false;view.Invalidate();RefreshSizes();state.Text="已恢复像素单位";});
        Caption(tools,"停止后可在当前帧上操作");
        view.MouseClick+=ClickPoint;
        view.Paint+=PaintFrame;
        FormClosing+=(_,_)=>{active?.Cancel();Kill();};
        FormClosed+=(_,_)=>view.Image?.Dispose();
    }

    internal void Demo()
    {
        var folder=Path.Combine(root,"data/public/neu-det/samples");
        Run("image",new[]{"scratches_241","crazing_241","inclusion_242","patches_241","pitted_surface_241","rolled-in_scale_241"}
            .Select(name=>Path.Combine(folder,name+".jpg")).ToArray());
    }
    void AddRow(string path, JsonElement data)
    {
        bool bad=data.TryGetProperty("invalid",out _);
        bool hit=!bad && data.GetProperty("labels").GetArrayLength()>0;
        if(hit)hits++;
        if(bad)failed++;
        var text=bad?"失败":hit?string.Join("、",data.GetProperty("labels").Deserialize<string[]>()!):"未检出";
        images.Add((path,data));
        batch.Items.Add(text+"   "+Path.GetFileName(path));
        summary.Text=$"共 {images.Count} 张 · 疑似 {hits} · 失败 {failed}　点击回看";
    }
    void Choose(bool video)
    {
        using var dialog=new OpenFileDialog{Multiselect=!video,Filter=video?"视频|*.mp4;*.avi;*.mov;*.mkv":"图片|*.png;*.jpg;*.jpeg;*.bmp"};
        if(dialog.ShowDialog()==DialogResult.OK)Run(video?"video":"image",dialog.FileNames);
    }
    void Kill()
    {
        try{if(worker is {HasExited:false})worker.Kill(true);}catch(InvalidOperationException){}
    }
    void Launch()
    {
        var info=new ProcessStartInfo("python","-B -u -m scripts.steel_worker"){
            WorkingDirectory=root,UseShellExecute=false,CreateNoWindow=true,RedirectStandardInput=true,
            RedirectStandardOutput=true,StandardInputEncoding=new UTF8Encoding(false),StandardOutputEncoding=Encoding.UTF8
        };
        info.Environment["PYTHONUTF8"]="1";
        worker=Process.Start(info)??throw new IOException("无法启动 Python");
    }
    async Task<JsonElement> Step(string kind,string path, CancellationToken token)
    {
        object[]? trigger=kind=="camera" && plc.Checked ? [host.Text.Trim(),(int)port.Value,(int)unit.Value,(int)address.Value] : null;
        await worker!.StandardInput.WriteLineAsync(JsonSerializer.Serialize(new{kind,path,plc=trigger})).ConfigureAwait(false);
        var line=await worker.StandardOutput.ReadLineAsync(token).AsTask().WaitAsync(TimeSpan.FromSeconds(15),token).ConfigureAwait(false);
        if(line==null)throw new IOException("检测进程退出，请检查 Python 环境与依赖");
        var data=JsonSerializer.Deserialize<JsonElement>(line);
        if(data.TryGetProperty("error",out var error))throw new IOException(error.GetString());
        return data;
    }
    async void Run(string kind,string[] paths)
    {
        if(active!=null)return;
        using var cancel=new CancellationTokenSource();active=cancel;
        var token=cancel.Token;
        Text="Defect Vision   /   钢带六类缺陷复核站";batch.Enabled=false;batch.Items.Clear();images.Clear();hits=failed=0;
        summary.Text=kind=="image"?"批检中 · "+paths.Length+" 张":"相机和视频取中心方形";
        foreach(Control c in controls.Controls)c.Enabled=c==stop;
        foreach(Control c in Controls)if(c is FlowLayoutPanel && c!=controls)c.Enabled=false;
        state.Text="正在连接本地检测进程…";start=end=null;calibrating=false;
        int frame=0, retries=0;
        try{
            Launch();
            foreach(var path in paths){
                do{
                    token.ThrowIfCancellationRequested();
                    JsonElement data;
                    try{data=await Step(kind,path,token);}
                    catch(IOException e) when(kind=="image" && !token.IsCancellationRequested && worker is {HasExited:false}){
                        data=JsonSerializer.SerializeToElement(new{invalid=e.Message});
                    }
                    catch(Exception e) when((e is IOException or TimeoutException) && kind=="camera" && !token.IsCancellationRequested && retries<3){
                        state.Text=$"{e.Message} · 重连 {++retries}/3";Kill();worker?.Dispose();
                        await Task.Delay(1000,token);Launch();continue;
                    }
                    token.ThrowIfCancellationRequested();
                    if(kind=="image")AddRow(path,data);
                    if(data.TryGetProperty("invalid",out var invalid)){
                        source=kind+" / "+Path.GetFileName(path)+" #"+(++frame);
                        tags=[];boxes=Array.Empty<int[]>();spans=Array.Empty<double[]>();
                        var old=view.Image;view.Image=null;old?.Dispose();
                        result.Text="无效图像";result.ForeColor=Color.Orange;
                        state.Text=source+" · "+invalid.GetString();
                        details.Items.Clear(); Record("无效图像","");
                        if(kind!="image")await Task.Delay(100,token);
                        continue;
                    }
                    if(data.TryGetProperty("eof",out _)){state.Text="视频已结束";break;}
                    if(data.TryGetProperty("waiting",out var value)){
                        state.Text=$"PLC 当前值 {value} · 等待上升沿，画面保留上一帧";
                        await Task.Delay(200,token);continue;
                    }
                    retries=0;
                    Display(data,kind,path,++frame);
                    if(kind!="image")await Task.Delay(50,token);
                }while(kind!="image");
            }
        }catch(Exception e){if(!IsDisposed)state.Text=token.IsCancellationRequested?"已停止 · 当前帧可测量":"采集停止 · "+e.Message;}
        finally{
            Kill();worker?.Dispose();worker=null;active=null;
            if(!IsDisposed){
                batch.Enabled=true;
                if(images.Count>0 && !token.IsCancellationRequested && images.Count==paths.Length){
                    int first=images.FindIndex(row=>row.data.TryGetProperty("labels",out var hit)&&hit.GetArrayLength()>0);
                    batch.SelectedIndex=Math.Max(first,0); Text="钢带六类缺陷复核站 · "+summary.Text;
                }
                foreach(Control c in controls.Controls)c.Enabled=c!=stop;
                foreach(Control c in Controls)if(c is FlowLayoutPanel)c.Enabled=true;
            }
        }
    }
    void Display(JsonElement data,string kind,string path,int frame,bool replay=false)
    {
        using var bytes=new MemoryStream(data.GetProperty("image").GetBytesFromBase64());
        using var pic=Image.FromStream(bytes);
        var previous=view.Image;view.Image=new Bitmap(pic);previous?.Dispose();
        source=kind+" / "+Path.GetFileName(path)+" #"+frame;
        string key=kind+"|"+(kind=="image"?Path.GetDirectoryName(path):path)+"|"+pic.Size;
        if(key!=calibrationKey){scale=0;calibrationKey=key;}
        spans=data.GetProperty("spans_px").Deserialize<double[][]>()!;
        boxes=data.GetProperty("boxes").Deserialize<int[][]>()!;
        tags=data.GetProperty("box_labels").Deserialize<string[]>()!;
        bool detected=data.GetProperty("labels").GetArrayLength()>0;
        if(!replay){inspected++; if(detected)flagged++;}
        var status=detected?"疑似"+string.Join("、",data.GetProperty("labels").Deserialize<string[]>()!):"未检出 · 需复核";
        result.ForeColor=detected?Color.Orange:accent;
        result.Text=status+"  ·  "+boxes.Length+" 区";
        state.Text=$"{source}    {pic.Width} × {pic.Height}    算法 {data.GetProperty("ms")} ms    累计 {inspected} 帧    疑似 {flagged} 帧";
        RefreshSizes(); if(!replay)Record(status,JsonSerializer.Serialize(spans));
    }
    void RefreshSizes()
    {
        details.Items.Clear();
        details.Items.Add(scale>0?$"标尺 {scale:G6} mm/px":"未标定 · 单位 px");
        for(int i=0;i<spans.Length;i++)details.Items.Add($"#{i+1} {tags[i]}  {SizeText(spans[i][0])} × {SizeText(spans[i][1])}");
        if(boxes.Length==0)details.Items.Add("没有可测量的候选区");
    }
    string SizeText(double pixels)=>scale>0?$"{pixels*scale:F3} mm":$"{pixels:F1} px";
    void BeginMeasure(bool reference)
    {
        if(view.Image==null || active!=null){state.Text="请先采图并停止采集";return;}
        start=end=null;calibrating=reference;view.Invalidate();
        state.Text=reference?"点击参考标尺两端，当前参考长度 "+length.Value+" mm":"点击待测线段的起点和终点";
    }
    (float zoom,float x,float y) Transform()
    {
        var img=view.Image!;
        float z=Math.Min((float)view.ClientSize.Width/img.Width,(float)view.ClientSize.Height/img.Height);
        return (z,(view.ClientSize.Width-img.Width*z)/2,(view.ClientSize.Height-img.Height*z)/2);
    }
    void ClickPoint(object? sender,MouseEventArgs e)
    {
        if(active!=null||view.Image==null||e.Button!=MouseButtons.Left)return;
        var (z,x,y)=Transform();
        var p=new PointF((e.X-x)/z,(e.Y-y)/z);
        if(p.X<0||p.Y<0||p.X>=view.Image.Width||p.Y>=view.Image.Height)return;
        Measure(p);view.Invalidate();
    }
    void Measure(PointF p)
    {
        if(start==null||end!=null){start=p;end=null;state.Text="已选起点，请点击终点";return;}
        double distance=Math.Sqrt(Math.Pow(p.X-start.Value.X,2)+Math.Pow(p.Y-start.Value.Y,2));
        if(distance<(calibrating?10:0.1)){state.Text="两点距离过短，标定至少需要 10 px，请重选终点";return;}
        end=p;
        if(calibrating){
            scale=(double)length.Value/distance;calibrating=false;RefreshSizes();
            state.Text=$"标定完成 · {scale:G6} mm/px";Record("标定",distance.ToString("G8",CultureInfo.InvariantCulture));
        }else{
            state.Text="手动测距 · "+SizeText(distance);Record("测距",distance.ToString("G8",CultureInfo.InvariantCulture));
        }
    }
    void PaintFrame(object? sender,PaintEventArgs e)
    {
        if(view.Image==null)return;
        var (z,x,y)=Transform();
        using var pen=new Pen(Color.Orange,2);
        for(int i=0;i<boxes.Length;i++){
            var b=boxes[i];float l=x+z*b[0],t=y+z*b[1];
            e.Graphics.DrawRectangle(pen,l,t,z*(b[2]-b[0]),z*(b[3]-b[1]));
            var caption=$"{i+1} {tags[i]}";
            var size=e.Graphics.MeasureString(caption,Font);
            var tx=Math.Max(0,Math.Min(l,view.Width-size.Width));
            var ty=t>=size.Height?t-size.Height:t;
            e.Graphics.FillRectangle(Brushes.Black,tx,ty,size.Width,size.Height);
            e.Graphics.DrawString(caption,Font,Brushes.Orange,tx,ty);
        }
        if(start is PointF a){
            pen.Color=Color.Cyan;
            e.Graphics.DrawEllipse(pen,x+a.X*z-3,y+a.Y*z-3,6,6);
            if(end is PointF b)e.Graphics.DrawLine(pen,x+a.X*z,y+a.Y*z,x+b.X*z,y+b.Y*z);
        }
    }
    void Record(string status,string pixels)
    {
        string safe=source.Replace("\"","\"\"");
        log.Add($"{DateTime.Now:O},\"{safe}\",{status},\"{pixels}\",{scale.ToString("G9",CultureInfo.InvariantCulture)},\"{JsonSerializer.Serialize(boxes)}\",{string.Join("|",tags)}");
    }
    void Export()
    {
        using var dialog=new SaveFileDialog{Filter="CSV|*.csv",FileName=$"steel-{DateTime.Now:yyyyMMdd-HHmmss}.csv"};
        if(dialog.ShowDialog()!=DialogResult.OK)return;
        try{File.WriteAllLines(dialog.FileName,new[]{"时间,来源,事件,划痕长短轴或其他框宽高或手测距离px,毫米每像素_0表示未标定,候选框xyxy,逐框类别"}.Concat(log),new UTF8Encoding(true));}
        catch(Exception e){state.Text=e.Message;}
    }
    internal void SmokeTest()
    {
        Opacity=0; ShowInTaskbar=false; Show(); PerformLayout();
        try{

            Demo();
            var timer=Stopwatch.StartNew();
            while(active!=null && timer.Elapsed.TotalSeconds<25){Application.DoEvents();Thread.Sleep(10);}
            if(active!=null || inspected!=6 || flagged!=6)throw new Exception("批检失败 "+state.Text);
            if(batch.Items.Count!=6||batch.SelectedIndex!=0||hits!=6)throw new Exception("列表失败");
            string[] expected={"划痕","龟裂","夹杂","斑块","麻点","氧化皮压入"};
            for(int i=0;i<6;i++){
                batch.SelectedIndex=i;
                if(!result.Text.Contains(expected[i])||!tags.Contains(expected[i]))throw new Exception("样本异常 "+expected[i]);
            }
            batch.SelectedIndex=0;
            if(inspected!=6 || log.Count!=6)throw new Exception("回看重复计数");
            BeginMeasure(true);Measure(new(10,10));Measure(new(110,10));
            if(Math.Abs(scale-.1)>1e-6||boxes.Length==0||flagged!=6||spans.Length!=boxes.Length)throw new Exception("校验失败");
            BeginMeasure(false);Measure(new(20,20));Measure(new(50,60));
            if(log.Count!=8||!state.Text.Contains("mm")||!state.Text.Contains((5.0).ToString("F3")))throw new Exception("测量失败");
            scale=0;start=end=null;RefreshSizes();state.Text="样本  scratches_241.jpg    /    200 × 200 px    /    钢带表面复核";
            using var bmp=new Bitmap(Width,Height);DrawToBitmap(bmp,new Rectangle(0,0,Width,Height));
            if(Environment.GetEnvironmentVariable("DV_TEST_RENDER")=="1")bmp.Save("station.png");
            view.Image?.Dispose();
        }finally{Kill();worker?.Dispose();}
    }
}

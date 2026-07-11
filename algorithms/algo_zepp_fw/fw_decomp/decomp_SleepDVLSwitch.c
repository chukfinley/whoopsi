// SleepDVLSwitch -- GTS2 NEWTON_W_4.4.1.1.fw, forced disasm + no-return fix

/* WARNING: Globals starting with '_' overlap smaller symbols at the same address */

void FUN_08023c50(int param_1)

{
  int iVar1;
  undefined4 uStack_30;
  undefined4 uStack_2c;
  
  FUN_0800831c(&uStack_30,0x20);
  thunk_EXT_FUN_000bba84(&uStack_30,0x20);
  thunk_EXT_FUN_000bbc18(2,0x8023ca0,&uStack_30,param_1);
  iVar1 = _DAT_08023cb8;
  *(char *)(_DAT_08023cb8 + 9) = (char)param_1;
  if (param_1 == 1) {
    func_0x08023bd0();
    uStack_30 = 0;
    uStack_2c = 0;
    func_0x080f68e8(&uStack_30);
    *(undefined4 *)(iVar1 + 0x2c) = uStack_30;
    *(undefined4 *)(iVar1 + 0x30) = uStack_2c;
  }
  return;
}



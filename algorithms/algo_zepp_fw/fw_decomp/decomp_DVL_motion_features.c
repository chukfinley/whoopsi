// DVL_motion_features -- GTS2 NEWTON_W_4.4.1.1.fw, forced disasm + no-return fix

/* WARNING: Globals starting with '_' overlap smaller symbols at the same address */

void FUN_0802396c(void)

{
  char cVar1;
  char cVar2;
  undefined1 *puVar3;
  undefined4 uVar4;
  int iVar5;
  float *pfVar6;
  int iVar7;
  float *pfVar8;
  int iVar9;
  undefined4 *puVar10;
  int *piVar11;
  int *piVar12;
  int iStack_48;
  undefined4 uStack_44;
  undefined4 uStack_40;
  float fStack_3c;
  undefined1 auStack_38 [32];
  
  FUN_0800831c(&iStack_48,0x20);
  thunk_EXT_FUN_000bba84(&iStack_48,0x20);
  thunk_EXT_FUN_000bbc18(2,0x8023b3c,&iStack_48);
  iVar5 = _DAT_08023b4c;
  if (*(char *)(_DAT_08023b4c + 9) == '\0') {
    return;
  }
  piVar11 = (int *)(_DAT_08023b4c + 0x3c);
  if (*(char *)(_DAT_08023b4c + 0x40) == '\x02') {
    func_0x080e5650((int)*(short *)(_DAT_08023b4c + 0xe));
    *(undefined2 *)(iVar5 + 0x10) = 0;
  }
  iVar7 = _DAT_08023b4c;
  piVar12 = (int *)(_DAT_08023b4c + 0x34);
  if (*(char *)(iVar5 + 0x40) == '\x03') {
    *(undefined2 *)(iVar5 + 0x10) = 0;
    uStack_44 = 0;
    uStack_40 = 0;
    fStack_3c = 0.0;
    FUN_080f6750(&uStack_44);
    if (fStack_3c == 0.0) {
      FUN_0800831c(auStack_38,0x20);
      thunk_EXT_FUN_000bba84(auStack_38,0x20);
      thunk_EXT_FUN_000bbc18(2,0x8023b50,auStack_38);
      FUN_0800831c(auStack_38,0x20);
      thunk_EXT_FUN_000bba84(auStack_38,0x20);
      iStack_48 = (int)*(char *)(iVar5 + 0x40);
      thunk_EXT_FUN_000bbc18(2,0x8023b7c,auStack_38,(int)*(char *)(iVar7 + 0x38));
    }
    puVar10 = _DAT_08023bc8;
    cVar1 = *(char *)(iVar7 + 0x38);
    if (cVar1 == '\x03') {
      *_DAT_08023bc8 = uStack_44;
      puVar10[1] = uStack_40;
      puVar10[2] = fStack_3c;
      pfVar6 = (float *)*piVar12;
      pfVar8 = (float *)*piVar11;
      puVar10[3] = (*pfVar6 + *pfVar8) / 6.0;
      puVar10[4] = (pfVar6[1] + pfVar8[1]) / 6.0;
      puVar10[5] = (pfVar6[2] + pfVar8[2]) / 6.0;
      puVar10[6] = (pfVar6[3] + pfVar8[3]) / 6.0;
      *(undefined1 *)(iVar5 + 8) = 0xff;
      goto LAB_08023b04;
    }
    *(undefined1 *)(iVar5 + 8) = 1;
    if (cVar1 != -1) {
      FUN_0800831c(auStack_38,0x20);
      thunk_EXT_FUN_000bba84(auStack_38,0x20);
      thunk_EXT_FUN_000bbc18(2,0x8023bb4,auStack_38);
      goto LAB_08023b04;
    }
    FUN_0800831c(auStack_38,0x20);
    thunk_EXT_FUN_000bba84(auStack_38,0x20);
    cVar1 = *(char *)(iVar5 + 0x40);
    cVar2 = *(char *)(iVar7 + 0x38);
    puVar3 = &stack0xfffffff8;
  }
  else {
    *(undefined1 *)(iVar5 + 8) = 1;
    FUN_0800831c(&uStack_44,0x20);
    thunk_EXT_FUN_000bba84(&uStack_44,0x20);
    cVar1 = *(char *)(iVar5 + 0x40);
    cVar2 = *(char *)(iVar7 + 0x38);
    puVar3 = &stack0xffffffec;
  }
  iStack_48 = (int)cVar1;
  thunk_EXT_FUN_000bbc18(2,0x8023b7c,puVar3 + -0x30,(int)cVar2);
LAB_08023b04:
  *(undefined1 *)(iVar7 + 0x38) = *(undefined1 *)(iVar5 + 0x40);
  *(undefined1 *)(iVar5 + 0x40) = 0;
  uVar4 = uRam08023bcc;
  iVar9 = *piVar11;
  iVar7 = *piVar12;
  iVar5 = 0;
  do {
    puVar10 = (undefined4 *)(iVar9 + iVar5 * 4);
    *(undefined4 *)(iVar7 + iVar5 * 4) = *puVar10;
    iVar5 = (int)(char)((char)iVar5 + '\x01');
    *puVar10 = uVar4;
  } while (iVar5 < 4);
  return;
}


